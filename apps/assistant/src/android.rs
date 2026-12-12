//! The library of the Android app: `dev.npu.assistant.Native`.
//!
//! A thread of ours loads the models and answers, one question at a time;
//! the app passes questions in and polls for what there is to show.

use crate::Assistant;
use jni::{
    JNIEnv,
    objects::{JClass, JShortArray, JString},
    sys::{JNI_FALSE, JNI_TRUE, jboolean, jstring},
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::{Mutex, mpsc},
    time::Instant,
};

/// Audio the encoder takes: 10 s.
const FRAMES: usize = 512;

unsafe extern "C" {
    fn __android_log_write(
        priority: i32,
        tag: *const std::ffi::c_char,
        text: *const std::ffi::c_char,
    ) -> i32;
}

/// The library's messages, to the system log under the tag "assistant".
struct Logcat;

impl log::Log for Logcat {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let priority = match record.level() {
            log::Level::Error => 6,
            log::Level::Warn => 5,
            _ => 4,
        };
        let text = std::ffi::CString::new(record.args().to_string().replace('\0', " "));
        if let Ok(text) = text {
            unsafe { __android_log_write(priority, c"assistant".as_ptr(), text.as_ptr()) };
        }
    }

    fn flush(&self) {}
}

enum Question {
    Audio(Vec<f32>),
    Text(String),
}

/// What the app shows.
struct State {
    status: String,
    question: String,
    answer: String,
    ready: bool,
    busy: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    status: String::new(),
    question: String::new(),
    answer: String::new(),
    ready: false,
    busy: false,
});

/// Where questions go, once the thread runs.
static QUESTIONS: Mutex<Option<mpsc::Sender<Question>>> = Mutex::new(None);

fn update(f: impl FnOnce(&mut State)) {
    f(&mut STATE.lock().unwrap_or_else(|e| e.into_inner()));
}

fn string(env: &mut JNIEnv, s: &JString) -> String {
    env.get_string(s).map(Into::into).unwrap_or_default()
}

/// Starts loading the models of directories `whisper` and `chat`, the
/// DSP's code going to `cache`. Once only.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_npu_assistant_Native_load(
    mut env: JNIEnv,
    _class: JClass,
    whisper: JString,
    chat: JString,
    cache: JString,
) {
    let mut questions = QUESTIONS.lock().unwrap_or_else(|e| e.into_inner());
    if questions.is_some() {
        return;
    }
    let (whisper, chat, cache) = (
        string(&mut env, &whisper),
        string(&mut env, &chat),
        string(&mut env, &cache),
    );
    let _ = log::set_logger(&Logcat).map(|()| log::set_max_level(log::LevelFilter::Info));
    // The library writes the DSP's code to the temporary directory.
    unsafe { std::env::set_var("TMPDIR", cache) };
    let (sender, receiver) = mpsc::channel();
    *questions = Some(sender);
    std::thread::spawn(move || {
        let run = catch_unwind(AssertUnwindSafe(|| answer_all(&whisper, &chat, receiver)));
        if let Err(panic) = run {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            update(|s| {
                s.status = format!("Failed: {message}");
                s.ready = false;
                s.busy = false;
            });
        }
        *QUESTIONS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    });
}

fn answer_all(whisper: &str, chat: &str, questions: mpsc::Receiver<Question>) {
    update(|s| s.status = "Loading the models…".into());
    let start = Instant::now();
    let mut assistant =
        match Assistant::load(Path::new(whisper), Path::new(chat), FRAMES, true, false) {
            Ok(assistant) => assistant,
            Err(e) => {
                update(|s| s.status = format!("Could not load the models: {e}"));
                return;
            }
        };
    let device = match (assistant.on_npu(), npu::device()) {
        (true, _) => "the DSP".to_string(),
        (false, Err(e)) => format!("the CPU ({e})"),
        (false, Ok(_)) => "the CPU (the DSP declined the models)".to_string(),
    };
    update(|s| {
        s.status = format!(
            "Ready: on {device}, loaded in {:.0} s",
            start.elapsed().as_secs_f32()
        );
        s.ready = true;
    });
    for question in questions {
        let answer = |piece: &str| update(|s| s.answer.push_str(piece));
        let times = match question {
            Question::Audio(audio) => {
                update(|s| s.status = "Listening…".into());
                assistant.ask(
                    &audio,
                    |text| {
                        update(|s| {
                            s.question = text.to_string();
                            s.status = "Thinking…".into();
                        })
                    },
                    answer,
                )
            }
            Question::Text(text) => {
                update(|s| s.status = "Thinking…".into());
                assistant.answer(&text, answer)
            }
        };
        update(|s| {
            s.busy = false;
            let rate = times.answer_tokens as f32 / times.answering.max(1e-3);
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

/// Starts on a question, unless the models are loading or busy.
fn ask(question: Question, text: String) -> jboolean {
    let mut accepted = false;
    update(|s| {
        if s.ready && !s.busy {
            s.busy = true;
            s.question = text;
            s.answer.clear();
            accepted = true;
        }
    });
    if !accepted {
        return JNI_FALSE;
    }
    let questions = QUESTIONS.lock().unwrap_or_else(|e| e.into_inner());
    match questions.as_ref().map(|q| q.send(question)) {
        Some(Ok(())) => JNI_TRUE,
        _ => {
            update(|s| s.busy = false);
            JNI_FALSE
        }
    }
}

/// Asks the question in 16 kHz mono audio.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_npu_assistant_Native_ask(
    env: JNIEnv,
    _class: JClass,
    pcm: JShortArray,
) -> jboolean {
    let length = env.get_array_length(&pcm).unwrap_or(0) as usize;
    let mut samples = vec![0i16; length];
    if env.get_short_array_region(&pcm, 0, &mut samples).is_err() {
        return JNI_FALSE;
    }
    let audio: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    log::info!(
        "{:.1} s of audio, at a loudness of {:.4}",
        audio.len() as f32 / crate::wav::RATE as f32,
        crate::loudness(&audio)
    );
    ask(Question::Audio(audio), String::new())
}

/// Asks the question in a WAV file, for tests.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_npu_assistant_Native_askFile(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jboolean {
    let path = string(&mut env, &path);
    match std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|b| crate::wav::read(&b))
    {
        Ok(audio) => ask(Question::Audio(audio), String::new()),
        Err(e) => {
            update(|s| s.status = format!("Could not read {path}: {e}"));
            JNI_FALSE
        }
    }
}

/// Asks a typed question.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_npu_assistant_Native_askText(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) -> jboolean {
    let text = string(&mut env, &text);
    ask(Question::Text(text.clone()), text)
}

/// What to show: the status, the question, the answer, then whether the
/// models are ready and whether they are busy, as "1" or "0", separated by
/// U+001F.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_npu_assistant_Native_poll(env: JNIEnv, _class: JClass) -> jstring {
    let mut text = String::new();
    update(|s| {
        let flag = |b: bool| if b { "1" } else { "0" };
        text = [
            s.status.as_str(),
            &s.question,
            &s.answer,
            flag(s.ready),
            flag(s.busy),
        ]
        .join("\u{1f}");
    });
    env.new_string(text)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}
