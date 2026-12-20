# npu

[![CI](https://github.com/kvark/npu/actions/workflows/ci.yml/badge.svg)](https://github.com/kvark/npu/actions)
[![Docs](https://docs.rs/npu/badge.svg)](https://docs.rs/npu)
[![Crates.io](https://img.shields.io/crates/v/npu.svg?label=npu)](https://crates.io/crates/npu)

**Portable neural-network inference directly on NPUs, in Rust.** No vendor SDKs, no runtimes, no ahead-of-time compilation.

`npu` lowers a small tensor-operation [IR](src/ir.rs) directly to the neural
processing unit present at run time — generating machine code, firmware
inferences, DSP shared objects, or MIL programs on the fly — and falls back to
the CPU for anything a device does not support.

## Supported hardware

| Hardware | OS | System interface | Vendor stack replaced |
|---|---|---|---|
| **AMD XDNA** (Ryzen AI — AIE2 & AIE2P) | Linux (≥ 6.14) | `amdxdna` kernel driver | XRT, xclbin, AIE compiler |
| **Intel NPU 4** (Lunar Lake) | Linux (≥ 6.3) | `intel_vpu` kernel driver | OpenVINO, Level Zero, NPU compiler |
| **Apple Neural Engine** (M- & A-series) | macOS, iOS | `AppleNeuralEngine.framework` | Core ML |
| **Qualcomm Hexagon DSP** (v68+, HVX & HMX) | Android | FastRPC (`libcdsprpc.so`) | Hexagon SDK, QNN, NNAPI |
| **CPU** | Everywhere | Reference, and the operations an NPU has no kernel for | — |

## Example

Build a graph, create a `Session`, and run it. `npu` discovers the device
and generates its code. The NPU runs every operation it has a kernel for,
and the CPU only the rest. Without an NPU there is no session:
`Session::new` panics and `Session::try_with_desc` returns why, and
`Session::new_cpu` is the reference on the CPU, by name.

```rust
use npu::{DType, Graph, Session, TensorType};

let mut g = Graph::new();
let x = g.input("x", TensorType::f32(&[1, 576]));
let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
let y = g.matmul_bt(x, w);
let y = g.silu(y);
g.set_outputs(&[y]);

let mut session = Session::new(g); // on the NPU, or panics
session.set("w", &weights);
session.set("x", &input);
session.run();
let y: &[f32] = session.output(0);
```

## Why npu

- **Zero vendor stack.** Nothing to build ahead of time and nothing to install
  beyond the OS kernel driver (on Linux, read/write access to
  `/dev/accel/accel0`, typically via the `render` group).
- **Compiled on the fly in pure Rust.** AIE2/AIE2P core binaries, Intel NPU 4
  firmware inferences and SHAVE kernels, and Hexagon v68/HVX/HMX shared objects
  are all encoded directly in Rust when a `Session` is created; on Apple
  platforms, `npu` emits MIL text compiled by `aned`.
- **Lean.** ~28K lines of Rust in `src/`, with only `libc` and `log` as
  dependencies.
- **CPU-verified.** Every backend is tested against the reference CPU
  implementation, and `Session::cpu_operations` reports why any op stayed on
  the CPU. `Session::try_run` returns what an NPU failed at, where `run`
  panics.

## Benchmarks at a glance

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) running from
a safetensors checkpoint via [`examples/smollm2`](examples/smollm2/main.rs),
producing the same text as the CPU:

| Device | Backend | Weights | Prompt | Decode (NPU vs CPU) |
|---|---|---|---|---|
| Ryzen 7 7840HS | AMD XDNA | `int8` | 0.19 s vs 0.58 s (512 tok) | 133 vs 135 tok/s |
| Core Ultra 5 226V | Intel NPU 4 | `bf16` | 0.17 s vs 1.12 s (575 tok) | 220 vs 63 tok/s |
| Core Ultra 5 226V | Intel NPU 4 | `int8` | 0.21 s vs 1.12 s (575 tok) | 320 vs 83 tok/s |
| Apple M3 | Apple Neural Engine | `bf16` | — | 179 vs 124 tok/s |
| iPhone SE (A15) | Apple Neural Engine | `bf16` | — | 83 vs 82 tok/s |
| OnePlus 9 (SD 888) | Qualcomm Hexagon | `bf16` | — | 33 vs 11 tok/s |

Try it locally:

```sh
cargo run --release --example info
cargo run --release --example smollm2 -- ~/models/SmolLM2-135M "The capital of France is"
```

## Examples & apps

- [`examples/info.rs`](examples/info.rs) — detect and describe the NPU on this machine.
- [`examples/smollm2`](examples/smollm2/main.rs) — SmolLM2-135M text generation on NPU or CPU (`--int8`, `--timing`).
- [`examples/gemv.rs`](examples/gemv.rs) — matrix-vector multiply benchmark against the CPU.
- [`examples/bench.rs`](examples/bench.rs) — chained operation microbenchmarks.
- [`apps/assistant`](apps/assistant) — on-device voice assistant (Whisper + Qwen3) running on Android, iOS, and desktop.

## Going deeper

Architecture notes for each backend (AIE2/AIE2P, Intel NPU 4 + SHAVE, Apple
Neural Engine + iOS runner, Qualcomm Hexagon HVX/HMX + Android runner) and full
benchmark tables live in [`docs/backends.md`](docs/backends.md).
