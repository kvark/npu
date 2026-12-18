# Backend Notes & Benchmarks

Technical details for each NPU backend, device setup, testing instructions, and
full SmolLM2 benchmark breakdowns.

## SmolLM2

[`examples/smollm2`](../examples/smollm2/main.rs) builds
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) in the IR and
generates text from a safetensors checkpoint:

```sh
cargo run --release --example smollm2 -- ~/models/SmolLM2-135M "The capital of France is"
cargo run --release --example smollm2 -- --cpu ~/models/SmolLM2-135M "The capital of France is"
```

`--int8` quantizes the matrices to `int8`, with a scale per row. `--timing`
has the NPU's cores count the cycles of each phase of their work
(`SessionDesc::timing`), and prints them.

On a Ryzen 7 7840HS, all of the model but the embedding lookup runs on the
NPU as it generates, a submission per token. Over a prompt, the NPU runs the
norms and matrix products, and the CPU the rope and attention between them,
of one chunk of 256 tokens while the NPU takes another. The text is the same
as the CPU's. A prompt of 512 tokens, then tokens/s at the start and on
average over 300 tokens:

| | NPU | CPU |
|---|---|---|
| `bf16` | 0.18 s, then 89, 86 | 0.57 s, then 89, 82 |
| `int8` | 0.19 s, then 143, 133 | 0.58 s, then 152, 135 |

On a Core Ultra 5 226V (Lunar Lake), all of the model but the embedding
lookup is one inference of the NPU, over a prompt and for each token. The
text is the CPU's until two tokens nearly tie. A prompt of 575 tokens, then
tokens/s on average over 300 tokens:

| | NPU | CPU |
|---|---|---|
| `bf16` | 0.17 s, then 220 | 1.12 s, then 63 |
| `int8` | 0.21 s, then 320 | 1.12 s, then 83 |

On an Apple M3, all of the model but the embedding lookup runs on the Neural
Engine, one program run per token, and generates the same text as the CPU over
300 tokens: 179 tokens/s on average (the CPU: 124). On an iPhone SE (3rd
generation, A15), the same text comes at 83 tokens/s, as fast as its CPU (82).

On a OnePlus 9 (Snapdragon 888), all of the model but the embedding lookup
runs on the DSP, a call per token, and generates the same text as the CPU
over 300 tokens. In tokens/s, at the start and on average over 300 tokens:

| | DSP | CPU |
|---|---|---|
| `bf16` | 36, 33 | 12, 11 |
| `int8` | 31, 27 | 11, 11 |

## AMD XDNA

The `amdxdna` driver (in Linux since 6.14) takes submissions directly: no XRT,
no xclbin. The code is for XDNA (AIE-ML) arrays; elsewhere, sessions run on the
CPU. A session takes four columns of the array: eight cores run one
program, generated from Rust with an instruction encoder and scheduler for
AIE2 ([`aie2`](../src/aie2)). A run of operations becomes one transaction that
the firmware executes, two operations at a time. For each, the memory tiles
send every core its command and inputs, weights stream from host memory, and
results gather back in the memory tiles for the operations after it. Only what
the host or a KV cache needs goes back to host memory. Products of many
tokens stream their input and weights in steps of 32 columns, and each core
keeps the sums of 32 tokens, so weights are read once for all of them.
Attention takes rows of the cache as matrices too: scores are four rows by
four heads, and outputs four heads by four columns.
[`firmware`](../examples/firmware.rs) measures what the firmware takes per
command.

The cores multiply native `bf16` into `f32` accumulators. Weights stay `bf16`,
read straight from the checkpoint, or come as `int8` with a scale per row:
their nibbles become `bf16` numbers next to constant high bytes. Matrix
products absorb the RMS norm before them and a residual addition or
`silu(gate) * up` after them; values headed for a KV cache are written
straight to their row.

On AIE2P (Strix), weights can also come in 4 bits (`DType::Q4`): blocks of
32 columns, each with a `bf16` scale and a zero point, as AMD's Ryzen AI
models keep them. The cores quantize each token's activations to signed `int8`
with a power-of-2 scale and multiply `int8` and `Q4` weights natively as 8 × 8
matrices of bytes into `int32` accumulators, unscaling and applying weight
scales afterward. A token's products with 52M of them take 0.77 ms on a Ryzen
AI 9 HX 370, `int8` ones 1.14 ms.

Needs read and write access to `/dev/accel/accel0`, usually through the
`render` group. Tests compare the NPU with the CPU: `cargo test --release`.

## Intel NPU 4

The `intel_vpu` driver (in Linux since 6.3) runs jobs of the NPU's firmware
directly: no OpenVINO, no Level Zero, no compiler. A session encodes each run
of operations that the NPU takes, such as a transformer whole, into one
inference: a schedule ([`schedule`](../src/ivpu/schedule.rs)) of two DMA
engines, the DPU and a SHAVE core of each of 5 tiles (one of 6 is fused off),
and the barriers between them. Schedules run themselves: they program the
barriers and bring the descriptors of their own tasks, so that a step costs
about 0.4 µs, where one that the firmware manages costs 17.

The planner ([`plan`](../src/ivpu/plan.rs)) splits values by rows over the
tiles, and keeps them in the tiles' memory from one operation to the next.
Weights stream in ahead of the products by them, over both DMA engines, to a
ring of their own, broadcast to the tiles that take them. Of a single row,
each tile takes a part of the output channels, so tokens are generated as
fast as their weights are read. What does not fit goes through DDR, some rows
at a time.

The DPUs ([`dpu`](../src/ivpu/dpu.rs)) multiply `bf16` into `f32` sums, as 1×1
convolutions. Float weights become `bf16` as they are set, and activations
are rounded to `bf16` on the fly by the DMA engines. Weights in `int8` stay
integers, at half the bytes: their high and low 4 bits are multiplied by one
after the other, each through a palette of the 16 values it stands for, and
the sums added, with their scales in the weights tables. The results are
those of `int8` weights as `bf16`, but products of several rows take twice as
long. Weights of `DType::P4` stay 4 bits each, a quarter of the bytes of
`bf16`, in one product: they are indices of a palette, which the tasks of the
DPUs get as the weights are set. Attention is two such products, by copies of the
KV cache that each write to it updates, the values transposed.

The rest runs on the SHAVE cores in `f32`: sums, products, functions, RMS
norms, rope and softmax. The cores run our own runtime
([`shave`](../src/ivpu/shave.rs)) and kernels
([`kernels`](../src/ivpu/kernels.rs)), generated in Rust from an encoding of
their instructions found by probing it. An assembler orders the instructions
of a kernel by when their results are ready, as the cores do not wait for them.

Positions must be inputs of the graph, for the host to read before a run: it
writes the angles of rope, and moves the targets of writes to the cache.
Columns of activations must be a multiple of 16. Gathers, `Q4` weights, layer
norms and attention that is windowed or not causal stay on the CPU, as do
operations with no product or attention next to them.

Needs read and write access to `/dev/accel/accel0`, usually through the
`render` group. Tests compare the NPU with the CPU: `cargo test --release
--test ivpu`.

## Apple Neural Engine

The Neural Engine runs programs that the `aned` daemon compiles, reached
through the private `AppleNeuralEngine.framework`: no Core ML, no
entitlements. A run of operations becomes one program in MIL text, with the
parameters it reads as constants; programs are compiled at the first run,
once parameters are bound. The daemon keeps compiled programs, so the next
session with the same weights starts in a fraction of a second instead of
seconds. Their sources stay in `SessionDesc::programs`: by default, in the
user's temporary directory.

The Neural Engine computes in `fp16`, so results follow the CPU's to about
1e-3 of their scale. Weights become `fp16`: `bf16` ones exactly unless out of
its range, and `int8` ones times their scales. Its own `silu` is off by
percents, so SiLU is built from `exp`; RMS norms are layer norms of `x` next
to `-x`. Programs are static: attention covers the whole KV cache, masked, and
rope angles come from the host. Values headed for a KV cache are attended to
straight from the program, and written to the cache by the host after it.

Tests compare the Neural Engine with the CPU: `cargo test --release`.

### iOS

On iOS, the same code runs inside an app, with no entitlements. `cargo run`
and `cargo test` for `aarch64-apple-ios` run on a connected iPhone or iPad
through [`tools/ios_runner.sh`](../tools/ios_runner.sh), a copy of Blade's
runner. It signs the executable as an app through Xcode, with automatic
provisioning, then installs and launches it with `devicectl`. The runner
needs an Apple ID in Xcode (a free team works), Developer Mode on the device,
and the device unlocked. Without rustup's iOS target, the standard library
builds from source:

```sh
RUSTC_BOOTSTRAP=1 cargo test --release --target aarch64-apple-ios -Zbuild-std=std,panic_abort --test ane
```

The process starts in a copy of the paths listed in `BLADE_IOS_RESOURCES`, so
a model directory under the current one can go along; see the top of the
runner.

The system keeps compiled programs until the app is reinstalled. The runner
reinstalls on every run, so each of its runs compiles anew: 8 to 12 s for
SmolLM2, where a launch of the installed app starts in 0.4 s.

## Qualcomm Hexagon

On Android, the compute DSP is reached through FastRPC, by the system's
`libcdsprpc.so`: [`info`](../examples/info.rs) describes it. Its process runs
in an unsigned protection domain, which loads shared objects that no one
signed: a session writes one, generated in Rust with an instruction encoder
for Hexagon v68 and its HVX vectors ([`hexagon`](../src/hexagon)), and the
DSP's loader takes it. A test checks every packet against LLVM's assembler,
when there is one.

Values live in one buffer that the host and the DSP share, coherent. A run of
operations is one call per HVX context, four of them, each with the list of
operations; the contexts split every operation and meet at a barrier between
operations. Only the first call passes the buffer, which FastRPC maps again
for each call at once; the others find it where the first leaves it, so a
buffer may take about 1.5 GB of the DSP's 3.5 GB of addresses. Weights that
only HMX reads stay out of it, in their packed copies. Weights stay `bf16`,
read straight from the checkpoint, or come as `int8` with a scale per row;
matrix rows are fetched into L2 ahead of use. HMX multiplies `f16`, yet packed
`int8` weights stay `int8`, half the memory, and become `f16` on their way
into VTCM, exactly, by integer operations on their bits: Qwen3 0.6B's pool
takes 0.94 GB rather than 1.53.

HVX on v68 computes `f32` in a format of its own, `qf32`, whose results are
within a step of IEEE ones, so results follow the CPU's to about 1e-5 of
their scale. It converts no integers to floats: `int8` weights become floats
by a magic number. The host patches each run's position into the operations:
rope tables and attention lengths.

Matrix products of 16 rows or more, of `bf16` or `int8` weights, run on HMX,
the DSP's matrix unit, which multiplies `f16` tiles of 32 × 32 in VTCM
([`matmul_hmx`](../src/hexagon/matmul_hmx.rs)). The host packs the weights
into tiles once, scaled by column so that `f16` holds them exactly. Each row
of inputs is scaled by a power of 2 and converted to `f16` for a single HMX
pass; results are stored as `f16`, widened to `f32`, and unscaled. While one HVX
context drives HMX, the others copy the next weights into VTCM and convert
the last results. The session takes HMX and VTCM from the system's compute
resource manager, through weak imports that the loader resolves. HMX
instructions are encoded by hand, from LLVM's definitions, since the
assembler that Rust ships lacks them.

Times of two products, 1536 × 576 and back, on the OnePlus 9, past the first
call of a run ([`bench`](../examples/bench.rs); `NPU_NO_HMX` keeps products on
HVX):

| Weights, rows | HMX | HVX |
|---|---|---|
| `bf16`, 32 | 0.57 ms | 5.1 ms |
| `bf16`, 128 | 1.15 ms | 22.3 ms |
| `int8`, 32 | 0.52 ms | 11.0 ms |
| `int8`, 128 | 1.13 ms | 49.1 ms |

The process must be allowed to reach `/dev/adsprpc-smd`, directly or through
the vendor's DSP service; an app loads `libcdsprpc.so` if it targets SDK 30
or below, or if its manifest names it in `<uses-native-library>`, which
only apps with Java code get. On a OnePlus 9 (Snapdragon 888), apps
and `adb shell` are allowed: its DSP is a Hexagon v68 with 4 HVX contexts,
4 MiB of VTCM and HMX. An app maps less of the DSP's memory than `adb
shell` does there, by a margin that is not simply a total: it refused a
pool of 720 MB beside about 1.5 GB of others, which `adb shell` took, yet
it holds 2.2 GB in five pools for Whisper base and Qwen3. On the Quest 3S, only
Meta's own apps are allowed, and there is no NNAPI driver: the DSP is out of
reach.

Tests compare the DSP with the CPU, on a phone that `adb` reaches, with
[`android-run.sh`](../tools/android-run.sh) as the runner:

```sh
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=<ndk>/toolchains/llvm/prebuilt/<host>/bin/aarch64-linux-android34-clang
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER="bash tools/android-run.sh"
cargo test --release --target aarch64-linux-android
```
