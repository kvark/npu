# npu

Runs neural networks on NPUs: AMD XDNA (Ryzen AI) and Intel's NPU 4 (Lunar
Lake) without a vendor runtime or compiler, the Apple Neural Engine on macOS
and iOS without Core ML, and the Hexagon DSP of Qualcomm chips without the
Hexagon SDK.

Models are graphs of tensor operations in a small public [IR](src/ir.rs):
products and convolutions, norms, rope and attention, functions of each value,
reductions of rows, and moves of data. Each is an operation of OpenVINO and of
Apple's MIL, or a few of them, and the CPU defines what it computes. A
`Session` lowers a graph for the device it finds at run time. On XDNA, the
machine code of the cores, the array setup and every data transfer are
generated in Rust, when the session is made, and so are the inferences
Intel's firmware runs, with the code of its SHAVE cores, and the DSP's
shared object on Hexagon; on the Neural Engine, programs are generated in
Apple's MIL and compiled by the system. There is nothing to build ahead for
a device, and nothing to install but the kernel driver. The CPU runs what
the device does not, and `Session::cpu_operations` says why.

```rust
let mut g = Graph::new();
let x = g.input("x", TensorType::f32(&[1, 576]));
let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
let y = g.matmul_bt(x, w);
let y = g.unary(Unary::Silu, y);
g.set_outputs(&[y]);

let mut session = Session::new(g); // on the NPU if there is one
session.set("w", &weights);
session.set("x", &input);
session.run();
let y: &[f32] = session.output(0);
```

The examples run on whichever NPU there is: [`info`](examples/info.rs) prints
it, [`gemv`](examples/gemv.rs) times a matrix-vector product on it against
the CPU, and [`bench`](examples/bench.rs) times operations in chains, of one
row or many. [`assistant`](apps/assistant) is an Android app that hears
questions with Whisper and answers them with Qwen3, on the phone's DSP.

## SmolLM2

[`examples/smollm2`](examples/smollm2/main.rs) builds
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) in the IR and
generates text from a safetensors checkpoint:

```sh
cargo run --release --example smollm2 -- ~/models/SmolLM2-135M "The capital of France is"
cargo run --release --example smollm2 -- --cpu ~/models/SmolLM2-135M "The capital of France is"
```

`--int8` quantizes the matrices to `int8`, with a scale per row. `--timing`
has the NPU's cores count the cycles of each phase of their work
(`SessionDesc::timing`), and prints them. `--bf16-activations` rounds the
inputs of the prompt's matrix products to `bf16`
(`SessionDesc::bf16_activations`), for speed.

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

On a Core Ultra 5 226V (Lunar Lake), the NPU runs the matrix products, an
inference per run of them, and the CPU the rest. The text is the same as the
CPU's, in every mode. A prompt of 550 tokens, then tokens/s on average over
300 tokens (from run to run, these vary by up to 10):

| | NPU | NPU, `--bf16-activations` | CPU |
|---|---|---|---|
| `bf16` | 0.48 s, then 40 | 0.36 s, then 42 | 1.08 s, then 64 |
| `int8` | 0.49 s, then 39 | 0.35 s, then 41 | 1.07 s, then 83 |

So the NPU takes prompts, and the CPU generates faster.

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
AIE2 ([`aie2`](src/aie2)). A run of operations becomes one transaction that
the firmware executes, two operations at a time. For each, the memory tiles
send every core its command and inputs, weights stream from host memory, and
results gather back in the memory tiles for the operations after it. Only what
the host or a KV cache needs goes back to host memory. Products of many
tokens stream their input and weights in steps of 32 columns, and each core
keeps the sums of 32 tokens, so weights are read once for all of them.
Attention takes rows of the cache as matrices too: scores are four rows by
four heads, and outputs four heads by four columns.
[`firmware`](examples/firmware.rs) measures what the firmware takes per
command.

The cores multiply only `bf16`. Activations stay `f32`: a factor splits into
`bf16` parts that sum to it, three of them against another activation and two
against a weight, so results follow the CPU's closely. Weights stay `bf16`,
read straight from the checkpoint, or come as `int8` with a scale per row:
their nibbles become `bf16` numbers next to constant high bytes. Matrix
products absorb the RMS norm before them and a residual addition or
`silu(gate) * up` after them; values headed for a KV cache are written
straight to their row.

On AIE2P (Strix), weights can also come in 4 bits (`DType::Q4`): blocks of
32 columns, each with a `bf16` scale and a zero point, as AMD's Ryzen AI
models keep them. The cores multiply them, as `int8` ones, as 8 × 8
matrices of bytes by slices of the activations, and only then by their
scales. A token's products with 52M of them take 0.77 ms on a Ryzen AI 9
HX 370, `int8` ones 1.14 ms.

Needs read and write access to `/dev/accel/accel0`, usually through the
`render` group. Tests compare the NPU with the CPU: `cargo test --release`.

## Intel NPU 4

The `intel_vpu` driver (in Linux since 6.3) runs jobs of the NPU's firmware
directly: no OpenVINO, no Level Zero, no compiler. A session encodes each run
of matrix products into an inference ([`inference`](src/ivpu/inference.rs))
whose workloads the firmware manages itself: two DMA engines, the DPU of
each of 5 tiles (one of 6 is fused off), and the barriers between them.
Products are 1×1 convolutions on the DPUs, whose registers
([`dpu`](src/ivpu/dpu.rs)) are set from Rust. The
[`pipeline`](src/ivpu/pipeline.rs) spreads output channels over the tiles.
It broadcasts each block of activations to all of them, and streams weights
through three buffers per tile, so loads overlap products: about 2 TFLOPS
on a product of 2048³, and 39 GB/s of weights for a single row.

The DPUs multiply `bf16` into `f32` sums. Weights become `bf16` as they are
set, `int8` ones exactly, with their scales in the weights tables.
Activations are rounded to `bf16` by the DMA engine with
`--bf16-activations`. Otherwise they go in two `bf16` parts that sum to them,
which the host splits before an inference, so results follow the CPU's to
about 1e-5. For a few rows the parts are stacked and the host adds their
results, so weights are read once.

Sums and products of values between products of `bf16` activations run on
the first SHAVE core of each tile, in `f32`, so that the products stay in
one inference. The core runs our own runtime and kernels, generated in Rust
([`shave`](src/ivpu/shave.rs)) from an encoding of its instructions found
by probing it: the runtime takes tasks off the core's FIFO, waits for their
barriers, calls the kernel and posts. A product, a sum of 512×576 values
and another product take 0.45 ms so, and 0.92 ms with the sum on the CPU,
between two inferences.

The rest of the graph runs on the CPU, between inferences. Generating is
bound by those: each takes about 130 µs, of which about 60 are the
firmware's. Columns of activations must be a multiple of 16.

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
through [`tools/ios_runner.sh`](tools/ios_runner.sh), a copy of Blade's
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
`libcdsprpc.so`: [`info`](examples/info.rs) describes it. Its process runs
in an unsigned protection domain, which loads shared objects that no one
signed: a session writes one, generated in Rust with an instruction encoder
for Hexagon v68 and its HVX vectors ([`hexagon`](src/hexagon)), and the
DSP's loader takes it. A test checks every packet against LLVM's assembler,
when there is one.

Values live in one buffer that the host and the DSP share, coherent. A run of
operations is one call per HVX context, four of them, each with the list of
operations; the contexts split every operation and meet at a barrier between
operations. Only the first call passes the buffer, which FastRPC maps again
for each call at once; the others find it where the first leaves it, so a
buffer may take about 1.5 GB of the DSP's 3.5 GB of addresses. Weights that
only HMX reads stay out of it, in their packed copies. Weights stay `bf16`, read straight from the checkpoint, or come as
`int8` with a scale per row; matrix rows are fetched into L2 ahead of use.
HMX multiplies `f16`, yet packed `int8` weights stay `int8`, half the
memory, and become `f16` on their way into VTCM, exactly, by integer
operations on their bits: Qwen3 0.6B's pool takes 0.94 GB rather than 1.53.

HVX on v68 computes `f32` in a format of its own, `qf32`, whose results are
within a step of IEEE ones, so results follow the CPU's to about 1e-5 of
their scale. It converts no integers to floats: `int8` weights become floats
by a magic number. The host patches each run's position into the operations:
rope tables and attention lengths.

Matrix products of 16 rows or more, of `bf16` or `int8` weights, run on HMX,
the DSP's matrix unit, which multiplies `f16` tiles of 32 x 32 in VTCM
([`matmul_hmx`](src/hexagon/matmul_hmx.rs)). The host packs the weights into
tiles once, scaled by column so that `f16` holds them exactly. Each row of
inputs is scaled by a power of 2 and split into two `f16` parts, both
multiplied; the accumulators are stored as `f16`, and what that misses is
stored too, so results follow the CPU's to about 1e-5 as well. While one HVX
context drives HMX, the others copy the next weights into VTCM and convert
the last results. The session takes HMX and VTCM from the system's compute
resource manager, through weak imports that the loader resolves. HMX
instructions are encoded by hand, from LLVM's definitions, since the
assembler that Rust ships lacks them.

Times of two products, 1536 x 576 and back, on the OnePlus 9, past the first
call of a run ([`bench`](examples/bench.rs); `NPU_NO_HMX` keeps products on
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
[`android-run.sh`](tools/android-run.sh) as the runner:

```sh
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=<ndk>/toolchains/llvm/prebuilt/<host>/bin/aarch64-linux-android34-clang
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER="bash tools/android-run.sh"
cargo test --release --target aarch64-linux-android
```
