//! Asks the assistant the question of a WAV file, or one typed.
//!
//! Usage: assistant [--cpu] [--int8] [--frames N] <whisper-dir> <chat-dir>
//!        <question.wav | "typed question">...

use std::{io::Write as _, path::Path, time::Instant};

use assistant::{Assistant, wav};

/// The library's warnings, to stderr.
struct Stderr;

impl log::Log for Stderr {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }
    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

fn main() {
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Warn));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let frames = (args.iter().position(|a| a == "--frames"))
        .map_or(1500, |i| args[i + 1].parse().expect("--frames"));
    let rest: Vec<&String> = (args.iter().enumerate())
        .filter(|&(i, a)| !a.starts_with("--") && (i == 0 || args[i - 1] != "--frames"))
        .map(|(_, a)| a)
        .collect();
    let [whisper, chat, questions @ ..] = &rest[..] else {
        eprintln!(
            "Usage: assistant [--cpu] [--int8] [--frames N] <whisper-dir> <chat-dir> \
             <question.wav | \"typed question\">..."
        );
        std::process::exit(2);
    };
    let start = Instant::now();
    let loaded = Assistant::load(
        Path::new(whisper),
        Path::new(chat),
        frames,
        flag("--int8"),
        flag("--cpu"),
    );
    let mut assistant = loaded.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    eprintln!(
        "Loaded in {:.1?}, on the NPU: {}",
        start.elapsed(),
        assistant.on_npu()
    );
    let print = |text: &str| {
        print!("{text}");
        std::io::stdout().flush().unwrap();
    };
    for question in questions {
        if question.ends_with(".wav") {
            let audio = std::fs::read(question)
                .map_err(|e| e.to_string())
                .and_then(|bytes| wav::read(&bytes));
            let audio = audio.unwrap_or_else(|e| {
                eprintln!("{question}: {e}");
                std::process::exit(1)
            });
            let times = assistant.ask(&audio, |q| println!("Q: {q}\nA: "), print);
            eprintln!(
                "\n[heard {:.1} s of audio in {:.2} s; {} prompt tokens in {:.2} s; \
                 {} answer tokens at {:.1}/s]",
                audio.len() as f32 / wav::RATE as f32,
                times.hearing,
                times.prompt_tokens,
                times.thinking,
                times.answer_tokens,
                times.answer_tokens as f32 / times.answering.max(1e-6),
            );
        } else {
            println!("Q: {question}\nA: ");
            let start = Instant::now();
            let (prompt, answer) = assistant.chat.answer(question, 256, print);
            eprintln!(
                "\n[{prompt} prompt tokens and {answer} answer tokens in {:.2?}]",
                start.elapsed()
            );
        }
        println!();
    }
}
