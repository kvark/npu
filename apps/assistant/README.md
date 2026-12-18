# assistant

A voice assistant that runs on the NPU: hold a button and ask, in English or
Russian, and [Whisper](https://huggingface.co/openai/whisper-base) hears the
question and [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) answers it, in
the same language, through the `npu` crate: on a phone's Hexagon DSP, or on
the CPU where the crate reaches no NPU. Nothing leaves the device.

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
| From the end of a Russian question of 4–6 s to the first token (Whisper base) | 0.2–2 s |
| Reading the question, to the first token, if needed (Qwen3 0.6B) | 0.3–0.4 s |
| Answering | 4.5–6 tokens/s |

The CLI times the first row with `--live`, hearing WAV files as they play.

The DSP answers faster for a while after a long run, as the 10 s encoder's
0.64 s: after the 5 s one, answers come at 4.5 tokens/s rather than 6. Votes
for its clocks (`HAP_power_set`) did not change that. Past 5 s, encoders
cost far more than the square of their frames: base takes 0.19 s for 5 s,
0.88 s for 7.7 s and 1.7 s for 10 s, and tiny 0.085, 0.36 and 0.72 s.

## The models

Each model is a directory of `config.json`, `tokenizer.json` and its
safetensors files, as on Hugging Face:

```sh
hf download openai/whisper-base config.json tokenizer.json model.safetensors --local-dir whisper-base
hf download Qwen/Qwen3-0.6B config.json tokenizer.json model.safetensors --local-dir Qwen3-0.6B
```

The app takes the first Whisper of its directory of models among
`whisper-base`, `whisper-tiny` and `whisper-tiny.en`. The multilingual ones
(base and tiny) hear English and Russian. Whisper picks between the two at
the first token of its transcript: offered all 99 languages, it takes short
Russian questions for Ukrainian or Bulgarian. `tiny.en` hears only English,
at the same cost as tiny.

On 40 requests to a voice assistant from Sber's
[Golos](https://huggingface.co/datasets/bond005/sberdevices_golos_10h_crowd)
(crowdsourced recordings on phones, many of brands and TV channels),
Whisper's words were wrong at these rates:

| Whisper | Word errors | On the DSP, 5 s of audio |
|---|---|---|
| tiny.en | 185% | — |
| tiny | 72% | 0.085 s |
| base | 62% | 0.19 s |
| small | 34% | (does not fit beside Qwen3) |

The same as Hugging Face's `transformers` within 2 points. Whisper small would
hear Russian best, but its pools take 2 GB of the DSP's memory, and Qwen3's
1.5 GB no longer fits. Qwen3 0.6B answers Russian fluently, if with facts
that are often wrong.

For a phone, `--save` writes them again with each weight in the type the
app takes: Qwen3's matrices in `int8`, with the scales of their rows, and
Whisper's in `bf16`. Qwen3 then takes 0.6 GB rather than 1.5 GB, and
Whisper half its room; they load converting nothing, and answer the same:

```sh
cargo run --release -- --cpu --int8 --save models whisper-base Qwen3-0.6B
```

For an Intel NPU, which generates as fast as it reads weights, `--quantize`
rounds Qwen3's matrices to 4 bits instead (`DType::P4`), a layer at a time,
by what a text makes of the inputs of each. The text is a file of the kind
of writing the model is to read, of some 25,000 tokens; one of 140 KB took
Qwen3 1.7B 32 minutes and 3 GB of memory on a Core Ultra 5 226V, on the
NPU. The model then takes 0.9 GB, loads in 2 s, and answers at 70 tokens/s
where `int8` makes 39, for 2.9% ± 2.3 more perplexity than `bf16`
(wikitext-2, 4096 tokens). A model saved so loads as it is, whatever the
flags:

```sh
cargo run --release -- --quantize text.txt --save models whisper-base Qwen3-1.7B
cargo run --release -- models/whisper-base models/Qwen3-1.7B "Why is the sky blue?"
```

## The command line

On a computer, or on the phone from `adb shell`, the same pipeline answers
WAV files and typed questions:

```sh
cargo run --release -- [--cpu] [--int8] [--hear] [--live] [--frames N] [--save DIR] [--quantize TEXT] whisper-base Qwen3-0.6B question.wav "Or a typed question?"
```

`--frames` is how much audio Whisper hears, in 20 ms frames: 1500 (30 s) by
default, 512 in the app. `--hear` only hears WAV files, a line of name,
language and text each. `ASSISTANT_LOG=debug` logs where Whisper's time
goes, and the DSP's pools.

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

`<models>` is the directory of `whisper-base` and `Qwen3-0.6B`, `models`
by default. A second argument names a WAV file to ask on start, for tests.
On Linux, `cpal` needs ALSA's headers (`libasound2-dev`).

On a Mac, both models run on the Neural Engine, all but the embedding
lookups and Whisper's convolution windows, layer norms, GELU and attention
over the audio, which the CPU takes. On an M3, a question of 1.7 s is heard
in 0.5 s, and the answer comes at 28 tokens/s (the CPU: 44), as one session
of 16 rows reads the prompt and answers. The first question compiles the
programs, in about 20 s; the system keeps them for later runs.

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
adb push whisper-base Qwen3-0.6B $D/
```

The app asks for the microphone on the first press of the button, and loads
the models in about 10 s. It reaches the DSP through the vendor's
`libcdsprpc.so`, which an app without code may load only if it targets SDK
30, as this one does; without it, the models run on the CPU, slowly.

For tests, the app asks a WAV file on start; `--es log debug` adds its
timings and the DSP's pools to the log:

```sh
adb shell am start -n dev.npu.assistant/android.app.NativeActivity --es wav $D/question.wav --es log debug
```

The library's messages go to the system log, under `assistant`.

### On iOS

The `app` binary, in a bundle with [`Info.plist`](ios/Info.plist), which
asks for the microphone and shows the app's documents in the Files app,
where the two model directories go. [`build.sh`](ios/build.sh) builds it,
has Xcode sign it with automatic provisioning, as `dev.npu.assistant` of
the team of your development certificate, and installs it on the connected
device. `MODELS` names a directory to copy into its documents, best the
one `--save` writes:

```sh
MODELS=models bash ios/build.sh
xcrun devicectl device process launch --device <device> --console dev.npu.assistant questions/q.wav   # a WAV file in the documents, for tests
```

A new bundle identifier needs an Apple ID signed in to Xcode (Settings >
Accounts); `BUNDLE_ID` picks another. Messages go to the console.

On an iPhone SE (3rd generation, A15), both models run on the Neural
Engine: the app is ready in 8 s, a question of 1.4 s is heard in 1.0 s, and
the answer comes at 15 to 19 tokens/s. The first start compiles the programs, in a
few minutes, and needs room on the phone besides the 0.7 GB of the saved
checkpoints: the system keeps the compiled programs, about as large as their
1.4 GB of `fp16` weights, and each program's weights stay in the app's
temporary directory only while it compiles. The system finds the programs
again after the app is updated. In memory, the models take 1.2 GB at most on
a Mac while they load, under the 2.2 GB an app may use on that iPhone, and
0.8 GB once the programs hold their weights and the app lets go of them.

Left idle for a dozen seconds, the phone lets go of the programs' weights
in turn, and reads them again at their next run: when the app kept a copy
of the weights, the first token after half a minute came 2 to 3 s late, in
0.2 s otherwise. Holding the button runs the programs that answer once, as
the question is asked, and the first token comes in 0.1 s.
