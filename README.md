# npu

Runs neural networks on NPUs, starting with AMD XDNA (Ryzen AI), without a
vendor runtime or compiler.

Models are graphs of tensor operations in a small public [IR](src/ir.rs). A
`Session` lowers a graph for the device it finds at run time: the machine code
of the cores, the array setup and every data transfer are generated in Rust,
when the session is made. There is nothing to build ahead for a device, and
nothing to install but the kernel driver. The CPU runs what the device does
not.

```rust
let mut g = Graph::new();
let x = g.input("x", TensorType::f32(&[1, 576]));
let w = g.parameter("w", TensorType::new(&[1536, 576], DType::BF16));
let y = g.matmul_bt(x, w);
let y = g.silu(y);
g.set_outputs(&[y]);

let mut session = Session::new(g); // on the NPU if there is one
session.set("w", &weights);
session.set("x", &input);
session.run();
let y: &[f32] = session.output(0);
```

## SmolLM2

[`examples/smollm2`](examples/smollm2/main.rs) builds
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) in the IR and
generates text from a safetensors checkpoint:

```sh
cargo run --release --example smollm2 -- ~/models/SmolLM2-135M "The capital of France is"
cargo run --release --example smollm2 -- --cpu ~/models/SmolLM2-135M "The capital of France is"
```

On a Ryzen 7 7840HS, all of the model but the embedding lookup runs on the
NPU, a submission per token, and generates the same text as the CPU: 53
tokens/s at the start, 43 on average over 300 tokens (the CPU: 42 and 37).

## AMD XDNA

The `amdxdna` driver (in Linux since 6.14) takes submissions directly: no XRT,
no xclbin. The code is for XDNA (AIE-ML) arrays; elsewhere, sessions run on the
CPU. A session takes four columns of the array: eight cores run one
program, generated from Rust with an instruction encoder and scheduler for
AIE2 ([`aie2`](src/aie2)). Each core waits for a command, runs its kernel and
streams the result back. A run of operations becomes one transaction that the
firmware executes.

The cores multiply only `bf16`. Activations stay `f32`: a factor splits into
`bf16` parts that sum to it, three of them against another activation and two
against a weight, so results follow the CPU's closely. Weights stay `bf16`,
read straight from the checkpoint. Matrix products absorb the RMS norm before
them and a residual addition or `silu(gate) * up` after them; values headed
for a KV cache are written straight to their row.

Needs read and write access to `/dev/accel/accel0`, usually through the
`render` group. Tests compare the NPU with the CPU: `cargo test --release`.
