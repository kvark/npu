# assistant

A voice assistant that runs on the phone's NPU: hold a button and ask, and
[Whisper](https://huggingface.co/openai/whisper-tiny.en) hears the question
and [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) answers it, on the
Hexagon DSP through the `npu` crate. Nothing leaves the phone.

Both models are graphs of the crate's IR, built from their Hugging Face
checkpoints at load time ([`whisper`](src/whisper.rs), [`qwen`](src/qwen.rs)),
with the log-mel spectrogram, the byte-level BPE tokenizer and the chat
template in plain Rust. Whisper hears up to 10 s; Qwen3 answers greedily,
without thinking, with `int8` weights, and its answer shows as it comes.

On a OnePlus 9 (Snapdragon 888), from the release of the button:

| Step | Time |
|---|---|
| Hearing a question of 3 s (Whisper tiny.en) | 0.7–0.9 s |
| Reading the prompt, to the first token (Qwen3 0.6B) | 0.4–0.5 s |
| Answering | 7 tokens/s |

## The models

Each model is a directory of `config.json`, `tokenizer.json` and its
safetensors files, as on Hugging Face:

```sh
hf download openai/whisper-tiny.en config.json tokenizer.json model.safetensors --local-dir whisper-tiny.en
hf download Qwen/Qwen3-0.6B config.json tokenizer.json model.safetensors --local-dir Qwen3-0.6B
```

## The command line

On a computer, or on the phone from `adb shell`, the same pipeline answers
WAV files and typed questions:

```sh
cargo run --release -- [--cpu] [--int8] [--frames N] whisper-tiny.en Qwen3-0.6B question.wav "Or a typed question?"
```

`--frames` is how much audio Whisper hears, in 20 ms frames: 1500 (30 s) by
default, 512 in the app. `ASSISTANT_PROFILE=1` prints where Whisper's time
goes.

## The Android app

[`build.sh`](android/build.sh) builds it without Gradle, from the Android
SDK (build tools, a platform, the NDK) and a JDK: the Rust library, then
`javac`, `d8`, `aapt2`, `zipalign` and `apksigner`, with the debug key.

```sh
bash android/build.sh
adb install -r android/build/assistant.apk
adb shell am start -n dev.npu.assistant/.MainActivity   # makes its directory
D=/sdcard/Android/data/dev.npu.assistant/files
adb push whisper-tiny.en Qwen3-0.6B $D/
```

The app asks for the microphone on its first start, and loads the models in
about 10 s. Its UI is [one activity](android/java/dev/npu/assistant/MainActivity.java)
over the [library](src/android.rs), which answers on a thread of its own,
polled by the UI. It reaches the DSP through the vendor's `libcdsprpc.so`,
which an app may load once its manifest names it (`<uses-native-library>`);
without it, the models run on the CPU, slowly.

For tests, the app asks a WAV file instead of the microphone:

```sh
adb shell am start -n dev.npu.assistant/.MainActivity --es wav $D/question.wav
```

The library's messages go to the system log, under `assistant`.
