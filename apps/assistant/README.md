# assistant

A voice assistant that runs on the NPU: hold a button and ask, and
[Whisper](https://huggingface.co/openai/whisper-tiny.en) hears the question
and [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) answers it, through the
`npu` crate: on a phone's Hexagon DSP, or on the CPU where the crate reaches
no NPU. Nothing leaves the device.

Both models are graphs of the crate's IR, built from their Hugging Face
checkpoints at load time ([`whisper`](src/whisper.rs), [`qwen`](src/qwen.rs)),
with the log-mel spectrogram, the byte-level BPE tokenizer and the chat
template in plain Rust. Whisper hears up to 10 s; Qwen3 answers greedily,
without thinking, with `int8` weights, and its answer shows as it comes.

The answer starts while the question is still being asked. As long as the
button is held, Whisper hears the recording so far, again whenever there is
a quarter of a second more, and the app shows the words. Qwen3 reads each
version of the question into its caches: the caches keep the tokens they
hold, and a prompt reads only from the first token that differs, so the
system's instructions are read once, at load. On release, what Whisper heard
last stands if only quiet came after it. Then the caches already hold the
whole prompt, and the first token of the answer is there. Otherwise Whisper
hears the whole recording again, and Qwen3 reads only the tokens that
changed. Whisper hears up to 5 s with an encoder of that size, and longer
audio with one of 10 s. On the CPU, hearing takes longer than speaking, so
the app waits for the release there.

On a OnePlus 9 (Snapdragon 888), all on the DSP:

| Step | Time |
|---|---|
| From the end of a question of 3–4 s to the first token of the answer | 0.01–0.36 s |
| Hearing it all again, if needed (Whisper tiny.en) | 0.35–0.45 s |
| Reading the question, to the first token, if needed (Qwen3 0.6B) | 0.3–0.4 s |
| Answering | 4.5–6 tokens/s |

The CLI times the first row with `--live`, hearing WAV files as they play.

The DSP answers faster for a while after a long run, as the 10 s encoder's
0.64 s: after the 5 s one, answers come at 4.5 tokens/s rather than 6. Votes
for its clocks (`HAP_power_set`) did not change that.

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

## The app

One UI in Rust for every platform ([`app`](src/app/mod.rs)): `winit` for the
window, `egui` drawn by [Blade](https://github.com/kvark/blade), and `cpal`
for the microphone. The models load and answer on a thread of their own
([`worker`](src/worker.rs)). Typed questions work too.

Blade draws with GLES on Android, Metal on Apple's systems and Vulkan
elsewhere ([`.cargo/config.toml`](.cargo/config.toml) picks GLES): phones
whose Vulkan is 1.1, such as those of Adreno 6xx, lack the dynamic rendering
that Blade's Vulkan backend draws with.

### On a computer

```sh
cargo run --release --bin app -- <models>
```

`<models>` is the directory of `whisper-tiny.en` and `Qwen3-0.6B`, `models`
by default. A second argument names a WAV file to ask on start, for tests.
On Linux, `cpal` needs ALSA's headers (`libasound2-dev`). On a Mac the
crate tries the Neural Engine, which has not run these models yet.

### On Android

[`build.sh`](android/build.sh) builds an APK without Gradle or Java, from the
Android SDK (build tools, a platform, the NDK): the Rust library, then
`aapt2`, `zipalign` and `apksigner`, with the debug key. The activity is the
system's `NativeActivity`, over [the library](src/android.rs).

```sh
bash android/build.sh
adb install -r android/build/assistant.apk
adb shell am start -n dev.npu.assistant/android.app.NativeActivity   # makes its directory
D=/sdcard/Android/data/dev.npu.assistant/files
adb push whisper-tiny.en Qwen3-0.6B $D/
```

The app asks for the microphone on the first press of the button, and loads
the models in about 10 s. It reaches the DSP through the vendor's
`libcdsprpc.so`, which an app without code may load only if it targets SDK
30, as this one does; without it, the models run on the CPU, slowly.

For tests, the app asks a WAV file on start:

```sh
adb shell am start -n dev.npu.assistant/android.app.NativeActivity --es wav $D/question.wav
```

The library's messages go to the system log, under `assistant`.

### On iOS

The `app` binary, in a bundle with [`Info.plist`](ios/Info.plist), which
asks for the microphone and shows the app's documents in the Files app,
where the two model directories go. The crate tries the Neural Engine there,
as on a Mac; neither has run these models yet. On a Mac with Xcode, for a
device of a team of yours:

```sh
cargo build --release --target aarch64-apple-ios --bin app
mkdir -p Assistant.app
cp target/aarch64-apple-ios/release/app ios/Info.plist Assistant.app/
codesign -s "Apple Development" Assistant.app   # with a provisioning profile as Assistant.app/embedded.mobileprovision
xcrun devicectl device install app --device <device> Assistant.app
```

This path is untested: the code builds for iOS, but no iPhone has run it.
