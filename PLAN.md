# Plan

What comes next, in the order it is worth doing. Numbers are of 2026-12-11
on a Ryzen 7 7840HS (XDNA, 8 cores of 4 columns), SmolLM2-135M, and say
whether they are measured or estimated.

| | Prompt of 512 tokens | Tokens/s: at the start, over 300 tokens, after the prompt |
|---|---|---|
| NPU `bf16` | 0.46 s | 79, 61, 38 |
| NPU `int8` | 0.49 s | 116, 81, 45 |
| CPU `bf16` | 0.57 s | 89, 82, 69 |
| CPU `int8` | 0.58 s | 152, 135, 103 |

The NPU leads over a prompt, and the CPU as it generates.

## 1. Commands of GEMMs over a prompt

Of the 460 ms, the NPU takes 392. They overlap, so they do not add up:

- **Commands.** 2400 of them, 80 a layer (QKV 16, O 16, gate and up 32, down
  16), each about 24 us whatever it computes: 58 ms. Measured.
- **Streams.** 3.3 GB of weights, read again for every 32 tokens, and 1.9 GB
  of `x`, a copy for each of 8 cores: about 170 ms with every channel busy,
  at 3.8 GB/s each. Computed from the sizes.
- **The cores.** Products, 110 to 170 ms at their peak (estimated), silu 41 ms
  and the pass over rows about 30 ms (measured).

### A. Twice the tokens of a command

The core's program and the lowering change, and nothing of the transport but
the dimensions of a descriptor.

- The parts of a step of `x` take 128 bytes a token, not 4 KB whatever the
  tokens.
- A GEMM with no residual (QKV, gate and up) leaves its output where its
  accumulators are: rows of a token by unit, after the transposes. The
  core's descriptor reads them a token at a time, in three dimensions: 16
  words, units apart by their tokens, tokens apart by 16 words.
- O and down keep an output of their own, which the residual streams into:
  they have 5 units a core.

| | Tokens | Core memory, of 51.7 KB | Commands a layer |
|---|---|---|---|
| QKV | 32 to 64 | 40.8 KB | 16 to 8 |
| O | 32 to 64 | 49 KB | 16 to 8 |
| gate and up | 32 to 48, 6 units, 2 passes | 42.9 KB | 32 to 22 |
| down | 32 to 64 | 49 KB | 16 to 8 |

That makes 1380 commands (24 ms less) and 2.0 GB of weights. The output of
QKV takes all of `MAX_SLOT`. Estimated: 400 to 420 ms.

### B. `x` through the memory tiles

- A step of `x` comes by the second channel of the cores, into `IN[0]` and
  `IN[1]` in turn (8 KB: 64 tokens), and splits in place. The commands go
  again before every two steps, as the ring of that channel is commands,
  then `IN[0]`, then `IN[1]`. Weights have the first channel to themselves.
- What gate and up make goes to down on chip: 0.75 GB less up, and 94 MB
  less down.
- The transport needs: values of many rows read up from their slot, by
  steps; the passes of a linear gathering in one slot; the halves of a slot
  meeting at an even step, as they do for 1536 columns.
- The accumulators then start past `IN[1]`, in 35 KB: down takes 48 tokens,
  or its residual last, through the ring of weights.
- `x` that the host has (QKV, O, gate and up) would take an operation to
  load each group, which costs about what it saves. Measure before.

### C. The cores

Silu of two vectors at a time, as its chains are bound by latency; the pass
over rows. The CPU's 70 to 80 ms of attention, norms and rope stay, with the
NPU idle: 0.2 s needs them off the path.

After each step: `cargo test --release`, the same text (`bf16` and `int8`),
the prompt of 512 tokens, and tokens/s.

## 2. Attention over a long cache

A token takes 12.7 ms at the start and 26.5 ms after 512 tokens: 27 us for
each row of the cache, against 6 on the CPU (measured). The stream of `k`
and `v` is about 2 ms of the 13.8 (estimated). The rest is the kernel: 3 of
8 cores, a row of `k` and of `v` split three times, once for each head of
`q`, and a drain of the pipeline for every vector.

1. `bench` gets attention over a cache of a given length: us a row, of the
   scores, the softmax and the values.
2. A row splits once for all heads of `q`, two rows at a time for their
   chains to overlap. Up to 2x. The program is 14.5 KB of 16.
3. All 8 cores: the rows of a group of heads divide among its cores (3, 3
   and 2), each giving its sums and its maximum, and an operation merges
   them. The merge is 0.5 ms a token over 30 layers: past 64 rows or so.
4. If still behind: scores and values as products in matrix mode, rows of
   `k` as the tokens of a GEMM and heads of `q` as rows of weights. About
   6x fewer multiplications a row, and a kernel written again.

Steps 3 and 4 sum in another order: the same text is likely, not certain.
The CPU's speed at 512 rows needs the cache 7x cheaper: steps 2 and 3, and
likely 4. At the start it is ahead by what operations cost each, which
attention does not change.

## 3. Memory shared with the GPU

A graph runs across a GPU and an NPU with no copy between them, and no CPU
in between, wherever the two reach the same memory. Where they do not (a
discrete GPU, a driver that refuses), the same interface copies.

- **What is shared:** the values of a session that the host sees, which are
  inputs, outputs and states. Not weights: each device keeps them its own
  way.
- **Who owns it:** `npu` allocates, and the GPU imports. An NPU wants its
  memory where its driver put it; a GPU maps what it is given. Importing
  into `npu` comes second, for inputs a GPU pipeline already has.
- **The interface:** `Memory::External`, as blade has it, and from a
  `Session` the handle of its memory with the bytes, type and layout of
  each value by name. Meganeura's bridge binds GPU buffers to them.
- **Order:** the NPU's wait returns before the GPU reads, and blade's sync
  point passes before the NPU runs. No CPU cache to flush between the two.

| System | NPU side | GPU side, in blade | State |
|---|---|---|---|
| Linux, AMD XDNA and Radeon | The pool as a DMA-BUF (`PRIME_HANDLE_TO_FD`); or host memory of the process, as a buffer of the user's (`amdxdna_drm_va_tbl`) | `External(Dma)`, or `HostAllocation` | Both ends are there (kernel 7.0, RADV, blade 0.9); not tried together |
| Linux, Intel NPU and GPU | DMA-BUF of its `accel` driver | `External(Dma)` | Needs a backend; the driver's part to check |
| macOS, Neural Engine and Apple GPU | Its IOSurfaces, which hold `fp16` in rows of its own | A buffer over the surface's memory | `External` is not implemented for Metal; `npu` copies `f32` in and out today |
| Windows | None: no backend there | `Win32` handles | With a backend, shared heaps of D3D12 for the NPUs it shows as compute devices |

1. On this machine, a test in Meganeura: a shader of blade writes values in
   the exported pool, the NPU reads them, and back. If the Radeon driver
   refuses the DMA-BUF, host memory given to both.
2. `npu`: the export, and the places of values.
3. Meganeura: buffers bound to them, and the copy where the import fails.
4. blade: `External` for Metal. `npu`: the Neural Engine's surfaces
   exported, with their layout.
5. Intel and Windows, as their backends come.

For SmolLM2 a value is 1 MB, so copies are not what it saves: it lets each
device take the operations it is best at. Whether this GPU beats the CPU at
attention of this size is not measured.
