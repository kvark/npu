//! Asks the assistant the question of a WAV file, or one typed.
//!
//! Usage: assistant [--cpu] [--int8] [--hear] [--live] [--frames N]
//!        [--save DIR] [--quantize TEXT] <whisper-dir> <chat-dir>
//!        <question.wav | "typed question">...
//!
//! With `--save`, it writes the models into `DIR`, each weight in the type
//! its session takes, as the app on a phone would rather load them: with
//! `--int8`, the chat model's matrices take half the room. With `--quantize`
//! too, those matrices are rounded to 4 bits, by what the text of the file
//! `TEXT` makes of their inputs, and the chat model it then asks is that one.
//!
//! With `--hear`, it only hears WAV files, printing each file's name, its
//! language and its text, a line each.
//!
//! With `--live`, it hears the WAV files after it as they play, in real time, as the app
//! hears a question while its button is held, and times the answer from the
//! end of the audio.

use std::{
    io::Write as _,
    path::Path,
    time::{Duration, Instant},
};

use assistant::{Assistant, wav};

fn main() {
    // ASSISTANT_LOG=debug shows the backend's pools, among others.
    let level = std::env::var("ASSISTANT_LOG")
        .ok()
        .and_then(|l| l.parse().ok());
    assistant::log_to_stderr(level.unwrap_or(log::LevelFilter::Warn));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| (args.iter().position(|a| a == name)).map(|i| &args[i + 1]);
    let frames = value("--frames").map_or(1500, |f| f.parse().expect("--frames"));
    let valued =
        |i: usize| i > 0 && ["--frames", "--save", "--quantize"].contains(&args[i - 1].as_str());
    // Arguments, each with whether --live came before it.
    let rest: Vec<(&String, bool)> = (args.iter().enumerate())
        .filter(|&(i, a)| !a.starts_with("--") && !valued(i))
        .map(|(i, a)| (a, args[..i].iter().any(|a| a == "--live")))
        .collect();
    let [(whisper, _), (chat, _), questions @ ..] = &rest[..] else {
        eprintln!(
            "Usage: assistant [--cpu] [--int8] [--hear] [--live] [--frames N] [--save DIR] \
             [--quantize TEXT] <whisper-dir> <chat-dir> <question.wav | \"typed question\">..."
        );
        std::process::exit(2);
    };
    let failed = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(1)
    };
    // The chat model rounded to 4 bits, where --save has it.
    let rounded = value("--quantize").map(|text| {
        let Some(dir) = value("--save") else {
            failed("--quantize writes the model where --save says".into())
        };
        let to = Path::new(dir).join(Path::new(chat).file_name().unwrap_or_default());
        let (start, cpu) = (Instant::now(), flag("--cpu"));
        let progress =
            |layer: usize, layers: usize| eprint!("\rRounding layer {layer} of {layers}");
        let done = assistant::qwen::quantize(Path::new(chat), Path::new(text), &to, cpu, progress);
        done.unwrap_or_else(|e| failed(e));
        eprintln!("\rRounded {chat} to 4 bits in {:.0?}", start.elapsed());
        to
    });
    let start = Instant::now();
    let loaded = Assistant::load(
        Path::new(whisper),
        rounded.as_deref().unwrap_or(Path::new(chat)),
        frames,
        flag("--int8"),
        flag("--cpu"),
    );
    let mut assistant = loaded.unwrap_or_else(|e| failed(e));
    eprintln!(
        "Loaded in {:.1?}, on the NPU: {}",
        start.elapsed(),
        assistant.on_npu()
    );
    if let Some(dir) = value("--save") {
        let (whisper, dir) = (Path::new(whisper), Path::new(dir));
        let saved = match rounded {
            Some(_) => assistant.save_whisper(whisper, dir),
            None => assistant.save(whisper, Path::new(chat), dir),
        };
        saved.unwrap_or_else(|e| failed(e));
    }
    let print = |text: &str| {
        print!("{text}");
        std::io::stdout().flush().unwrap();
    };
    for &(question, live) in questions {
        if question.ends_with(".wav") {
            let audio = std::fs::read(question)
                .map_err(|e| e.to_string())
                .and_then(|bytes| wav::read(&bytes));
            let audio = audio.unwrap_or_else(|e| {
                eprintln!("{question}: {e}");
                std::process::exit(1)
            });
            if flag("--hear") {
                let text = assistant.whisper.transcribe(&audio);
                println!("{question}\t{}\t{text}", assistant.whisper.language);
                continue;
            }
            let seconds = audio.len() as f32 / wav::RATE as f32;
            let mut late = 0.0;
            if live {
                // As the app hears it: after 0.5 s, whenever 0.25 s more
                // is there.
                let (start, mut listened) = (Instant::now(), 0.0);
                loop {
                    let played = start.elapsed().as_secs_f32();
                    if played >= seconds {
                        late = played - seconds;
                        break;
                    }
                    if played <= f32::max(listened + 0.25, 0.5) {
                        std::thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    listened = played;
                    let text = assistant.listen(&audio[..(played * wav::RATE as f32) as usize]);
                    eprintln!("[{played:.1} s: {text}]");
                }
            }
            let times = assistant.ask(&audio, |q| println!("Q: {q}\nA: "), print);
            if live {
                eprintln!(
                    "\n[the first token {:.2} s after the end of the audio]",
                    late + times.hearing + times.thinking
                );
            }
            eprintln!(
                "\n[heard {:.1} s of audio in {:.2} s; {} prompt tokens in {:.2} s; \
                 {} answer tokens at {:.1}/s]",
                seconds,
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
