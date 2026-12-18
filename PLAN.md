# Plan

What comes next, in the order it is worth doing. Numbers are of 2026-12-13
on a Ryzen 7 7840HS (XDNA, 8 cores of 4 columns), SmolLM2-135M, and say
whether they are measured or estimated.

The NPU comes first: graphs across the GPU and the NPU (section 6) wait
until the NPU takes what it can on its own, so that neither hides what the
other leaves.

| | Prompt of 512 tokens | Tokens/s over 300 tokens: from a short prompt, after that one |
|---|---|---|
| NPU `bf16` | 0.18 s | 86, 71 |
| NPU `int8` | 0.19 s | 133, 100 |
| CPU `bf16` | 0.57 s | 82, 64 |
| CPU `int8` | 0.58 s | 137, 94 |

The NPU leads over a prompt, and as it generates, but in `int8` from a
short prompt.

## 1. Sixteen cores

A context takes 4 columns of 4 cores, and sessions use 2 rows: the 8 shim
channels feed a core each. GEMMs are bound by the cores. Of 1500 tokens,
1280 columns by 1280 rows, as in Whisper's encoder: 8.97 ms (0.55 TFLOPS),
8.01 ms with `x` in `bf16` (0.61), and per core 5.5 ms of products, 0.85
of rows, 0.64 of parts and 0.62 waiting for the stream (measured). Each
core takes about 1.7 GB/s of its channel's 4.

Done, all measured:
- Rows 4 and 5 take the streams of rows 2 and 3, broadcast. A core and its
  partner share a channel, a command and its weights, and split the tokens
  of GEMMs past 16: each runs its loop over the chunks of `x` and of the
  residual of both, its body on its own half. Partners drop the chunks of
  other commands, which the low half of the first word counts, and take
  attention of a token, which the cores drop. The prompt: 0.30 s, not
  0.39.
- What streams. The parts of `x` take as long with their split skipped:
  they wait for `x`, which every pair streams whole, with its units'
  weights, at 4 B a cycle. So q, k and v share a GEMM (k and v took a pass
  each, for 12 units of rows), and an operation takes two groups of tokens,
  one on each half of the cores, which take twice the units: `x` streams
  to a pair for half as many operations. Halves of outputs take 192 KB of a
  memory tile, not 128. The prompt: 0.25 s.
- The rows of `bf16` weights take no turns between tokens.

The prompt of 512 tokens takes 0.25 s (`int8` 0.26, `bf16` activations
0.24); GEMMs of 1500 tokens by 1280 by 1280, as in Whisper's encoder,
5.7 ms (4.8 with `x` in `bf16`: 1.0 TFLOPS). Decode keeps its speed. Of
the prompt, the cores take 182 ms: products 89, rows 33, parts 20, idle
between commands 17, waits 10; the CPU 71 ms, with the NPU idle:
attention 60 (over 16 threads), norms 5, rope 4, writes to the cache 2.

What bounds GEMMs now is what streams to each pair, not the cores (all
measured): with the products skipped, or the split of `x` too, a GEMM of
512 tokens by 1536 by 576 takes as long, 1.07 ms, and so does the prompt,
whose NPU segments take 175 ms of its 248. It streams 8 operations of 64
tokens, a pair 12 units: 1.73 MB of weights and 1.18 MB of `x` a pair, at
2.7 GB/s; of 576 rows, 2.5 GB/s; of 192, 3.1. Reading each step of `x` in
one piece took 3% off: its pieces are not what costs. The CPU takes 72 ms
of the prompt: attention 60, norms 5, ropes 5, writes to the caches 2.

Done, all measured:
- The CPU works while the NPU runs a segment: each step of a session
  follows those that write what it reads or writes, or read what it
  writes, and the NPU takes the first segment that can go. SmolLM2's
  prompt goes in chunks of 256 tokens, for the CPU to attend to one while
  the NPU takes the products of the other. Threads of the CPU stay, as
  spawning 16 took 187 us an operation, and ropes keep tables of several
  positions. The prompt: 226 ms, not 247 (`int8` 241, not 263), the same
  text. Chunked, the NPU takes 190 ms (176 in one piece: each segment
  costs about 0.16 ms), and the CPU 69, all while the NPU runs.
- GEMMs take the RMS norm of their input: the weights of the norm stream
  first, each chunk of `x` goes by them in place as the squares of each
  token add up, of two `bf16` parts, and the products of each token go by
  its `1 / rms` before the rows, of 16 tokens at a time. The prompt's
  segments then hold the last products of one chunk and the first of the
  next, which the CPU waits for: SmolLM2 builds each chunk's products of
  the next layer after its own. The prompt: 179 ms, not 226 (`int8` 189,
  not 241), the same text. Of it, the cores take 197 Mcycles: products
  89, rows 37.5 (33 without norms), parts 33 (20), idle 12 (33).
- 64 tokens a core: GEMMs of SmolLM2 gain nothing. Their units fit core
  memory (39 KB of products) and the memory tiles' slots (192 KB a half)
  with 32, and past that take passes, each streaming `x` again. Of 192
  rows, 237 us, not 263.
- The norm's loop over each chunk of `x` takes 4 tokens an iteration,
  through pointers of its own, for its chains to overlap: parts 30.3
  Mcycles, not 33.7, and the prompt about 180 ms, not 181, as what streams
  to each pair bounds it. The whole chunk unrolled took parts to 28.8 for
  the same time and 416 more bytes of program. Every core takes the norm
  of every token, once for each pass.

Next:
1. Less to stream a pair: `x` through the memory tiles to every pair of a
   group (B), so the weights have the channels, 1.73 MB a pair of 2.9 of
   1536 rows. Slots of `x` contend with those of outputs, which take 384
   KB of each memory tile's 512 for the two operations at a time, and
   memory tile 1 sends packets to all cores at 4 GB/s: half of a pair's
   rate (estimated).
2. Attention of a prompt on the NPU, on branch `block-attention`: the same
   text, but the prompt takes 306 ms, not 247. Its loops wait on their
   latencies, as iterations never overlap, and `exp` alone takes 24 M
   cycles a core. Set aside.
3. Silu and the products wait for the stream: the products' loads of the
   far quads through the load B slot made a body 96 cycles, not 103, and
   the prompt 246 ms, not 247.

## 2. GEMMs over a prompt

Done: GEMMs of up to 64 tokens, their output over their products, and a ring
of eight input buffers. The prompt of 512 tokens takes 0.44 s (`int8` 0.46).
Commands were not what cost: twice the tokens a command gained nothing.

What a GEMM of 512 tokens, 576 columns by 576 rows, takes now (measured by
skipping each part, every chunk still streamed): 875 us. Of these, 588 us
remain with no products, parts or rows: the streams, about 1.9 MB a core at
3.8 GB/s, and commands. Products add 184 us, the rows 113, the parts 69.
Each core streams all of `x`: 62% of what it streams.

What the cores do, counted by their own clocks (`SessionDesc::timing`, or
`smollm2 --timing`), over the prompt of 512 tokens, per core: products 170 M
cycles (about ms), the rows 79, the parts 42, idle between commands 28,
waiting for the last output to go 7, waiting for the stream about 0. Marks
take about 75 cycles a buffer, taken out of these; the prompt takes 0.49 s
with them. So GEMMs are bound by the cores' work, not by the stream: the
skipped parts were what streams overlap. The products run at about 64% of
the multiplier's peak, and half of them are of the low parts of `x`, which
keep it `f32`. Every core splits all of `x` into its parts.

### B. `x` through the memory tiles: tried, no gain

Built and correct (same text), then set aside, 2026-12-11. Each step of `x`
went to every core in the packets of memory tile 1, two steps at a time,
from a load of whole rows; the cores split it in place in `IN[0]` and
`IN[1]`, and the weights had the shim channels to themselves.

- GEMMs of 64 tokens that share their `x`, so loaded once: 116 us each,
  as before. Of 16 tokens: 36 us, not 49.
- Each with its own `x`: 175 us. A load is an operation between GEMMs, and
  costs about 59 us, not the 10 us its bytes take: the GEMM after it waits
  for the one before to be done to be set up.
- The prompt of 512 tokens: 0.53 s, not 0.44.
- Without products a GEMM of 64 tokens took 60 us, with them 116. The
  counts (above) say why: the cores never wait for the packets, before B
  or with it, and their products are their own work. A lighter stream
  cannot help a GEMM until the cores take less.

### C. The cores

In the order of what they take (counts above):
- The rows, 79 ms, were 115: silu takes two vectors at a time, its chains
  bound by latency, which took the prompt from 0.44 s to 0.40. Silu is
  still most of them.
- The products, 170 ms: their tiles now load as the first products take
  them, 393 ms for the prompt, not 399. `SessionDesc::bf16_activations`
  rounds `x` to `bf16`, and streams it so: the host rounds what it makes
  (6 ms over the prompt) and the gate and up GEMMs write theirs, which
  only the down GEMM takes. The prompt takes 366 ms, the logits the same
  bits as with `x` streamed in `f32`. The cores round to the nearest, ties
  to even, as the host does: rounding toward minus infinity, their
  default, put logits of the prompt 0.13 below the CPU's in `bf16`, and
  0.0003 in `f32`; now 0.01 and 0.00004.
- The parts, 42 ms: the split of a chunk, unrolled, is 88 cycles of a
  bound of 64 (its conversions and stores share a slot), and took 3 ms off
  the prompt, half what the counts say: without marks the cores are near
  the stream. Split once where `x` is made, the cores would still copy it,
  32 stores a chunk: a few ms more, for new layouts of the pool, a split on
  the CPU and parts out of the GEMMs. Set aside.

The CPU's 70 to 80 ms of attention, norms and rope stay, with the NPU idle:
0.2 s needs them off the path.

After each step: `cargo test --release`, the same text (`bf16` and `int8`),
the prompt of 512 tokens, and tokens/s.

## 3. Attention over a long cache

Done: scores and values as products of 4 x 8 by 8 x 4 matrices, exact in
`f32` through `bf16` parts, 8 rows of the cache (two chunks) at a time.
Scores are four rows by four heads, of rows of `k` by `q` transposed, and
outputs four heads by four columns, of the weights by rows of `v`. Shuffles
take each between layouts: `q` once a command, the scores of 8 rows, and
rows of `v` to 4 columns of 8 rows. `exp` and the division by the sum take
two vectors at a time. A row of the cache takes 0.16 us a layer (`bench
attention`, 512 rows against 64), not 0.90: 66 tokens/s after the prompt,
not 38 (`int8` 90, not 45), and the same text. The NPU takes heads of 64,
and up to 4 of `q` for each of `k`.

A layer at 560 rows, on each of 3 cores: 45k cycles of scores, 21k of the
softmax and 42k of the outputs, with little waiting (measured). Next:
1. All 8 cores: the rows of a head of `k` divide among 2 cores (3 heads),
   each giving its sums and its maximum, and an operation merges them.
   1.8 ms a token at 660 rows, less 0.45 ms of the merge: about 9%, more
   past it (estimated). The merge needs `exp` in a kernel of its own,
   0.5 to 1 KB, and the program with timing has 80 bytes left.
2. The kernel: each turn of its loops waits on its chains of latency.
   More turns at once need registers and program memory.

## 4. Tokens past the weights

A token streams all the weights, 269 MB in `bf16`: 8.2 ms at the most that
the 8 channels of the shims carry from host memory, 4 bytes a cycle each
(1.03 GHz), and 4.1 ms in `int8`. The cores keep up: twice the work on each
chunk takes no longer (measured). A token from a short prompt takes 11.6 ms
(`int8` 7.5): the rest is not the weights.

Done: one submission a token, not two (a slice of everything was a node on
the CPU); the ropes of `q` and `k` in one operation, which the products
before them hide; outputs made visible as the host reads them, not 47 MB of
caches a run; and the next run lowered as the NPU runs. 0.3, 0.6, 0.4 and
0.3 ms a token (measured). Then the ropes in the product of `q`, `k` and
`v`, whose cores take whole heads, and streams from the host started only
once what they depend on is done, so the next operation's commands go out
before: attention then follows the product alone, and the operations of a
token go from 182 to 152. 0.2 ms a token in `int8` (142.6 to 147.0 tokens/s),
0.3 in `bf16` (89.5 to 91.7).

The cores' idle time, by what they wait for (measured, `int8`, before the
ropes went in the products): 5 us before a product after a product, 2 us
before a rope, 17 us before attention on its 3 cores, and 28 us before the
product of `o` after attention, which takes its time on 3 cores while the
others wait: about 45 us a layer, 1.35 ms a token.

What is left, of 152 operations a token: about 9 us between operations
that stream weights (`bench`, products of `int8` and `bf16`), with an
operation's output gathered and sent up again, and the cores' work before
and after their products; and attention, on 3 cores, past short caches,
which the other cores wait for. Its math takes no time that shows (skipped,
measured): the new rows of `k` and `v` go to the host and back, the cache
streams after them, and then `o` starts. The stream takes 4.4 us a token a
row of the cache, 512 bytes of `f32` a row on a core's channel. Next:
1. The new rows of `k` and `v` from the product's memory tile, so that the
   rows of the cache before them stream as it runs; then caches in `bf16`.
2. The firmware takes about 10 us an operation of 8 cores, which runs two
   operations ahead: it shows after short ones. Three ahead needs
   descriptors of the shims, of which inputs and writes take all 16.
3. Weights of 4 bits, repacked from GGUF's `Q4_0` and `Q4_1`: about 75 MB a
   token, 2.3 ms of stream (estimated), the cores widening them to 8.

## 5. Whisper's encoder

Whisper large-v3-turbo's encoder is 2.3 TFLOP a window of 30 s: 1.9 of
products and 0.4 of attention of 1500 tokens, unmasked (estimated). The
NPU takes the products today, at 0.6 TFLOPS: about 15 s for 94 s of audio,
where a Radeon 840M takes 1.9 s (reported) and a 780M should take about 1.
With 16 cores and faster products, about 4 s (estimated).

Done: GEMMs past 2048 columns, as Whisper's down products of 5120, in
parts of the columns of 64 steps at most, which a descriptor repeats: the
first takes the residual, if any, the rest add to what the one before
wrote. Products of the parts of all tokens go in turn, so what a part adds
to is written long before. Each part past the first streams the output
in and out again: 7.7 MB each way for a down product of a window of
Whisper.

Done: attention of many rows, unmasked, in `bf16`, on the partners of
sessions that round the inputs of GEMMs so (AIE2 alone). A task takes up
to 64 rows of `q` of a head, against all rows of `k` and `v` of its head
by blocks of 32, with a softmax online in base 2: its maxima are taken
again only when they grow past 8, and its weights come from a polynomial
of degree 2 and the bits of the exponent. Errors are 3e-3 of the largest
output, 1.3e-2 for scores 16 times as sharp. For 1500 tokens and heads of
64, a layer takes:

| heads | NPU | CPU |
|---|---|---|
| 6 (tiny) | 14.4 ms | 24.5 ms |
| 8 (base) | 18.8 ms | 33.7 ms |
| 20 (large-v3-turbo) | 46.8 ms | 119 ms |

Of the 18.8 ms of 8 heads, scores take 4, weights 4 and the products by
`v` 5 (by skipping each); the 6.4 left is the stream of `k` and `v` in
`f32`, 768 KB a task, on the input channel of each pair. `k` and `v` in
`bf16` halve it, and tasks of more rows of `q` share it more.

Whisper base's encoder of 1500 frames, timed by parts on this machine:

| | CPU | NPU | NPU, `bf16` |
|---|---|---|---|
| whole | 739 ms | 634 ms | 510 ms |
| GEMMs (NPU segments) | 208 ms | 96 ms | 96 ms |
| attention | 207 ms | (CPU) | 92 ms |
| GELU, on one thread of the CPU | 240 ms | 240 ms | 240 ms |
| adds, norms and the rest, on the CPU | 85 ms | 85 ms | 85 ms |
| error against the CPU | | 1.1e-4 | 5.5e-2 |

GELU's `erf` in `f64` on one thread costs more than attention did. Without
attention, `bf16` errs by 5.7e-3: the rest is the scores of `q` and `k` in
`bf16`, which Whisper makes sharp.

Done: lane-wise operations and layer norms on the host's threads. GELU
takes 31 ms rather than 250, adds 18 rather than 72, and the encoder 463,
381 and 260 ms rather than 739, 634 and 510. `erf` in `f32` was 18%
faster alone, off by 1.4e-4 of GELU near 0: not taken.

Done: sessions in turn, as the assistant's encoder and decoder. Each has a
hardware context of its own, and the array loses its code, locks and
rings to the context of another: a session takes them again before its
next submission when another ran since, in 1.3 ms. Before, the first
session's next run waited forever.

The assistant's transcripts of the 8 spoken words of ALSA's tests, alone
and in a row, are the same on the CPU, on the NPU and on the NPU in
`bf16`. Of a clip of 1.4 s (256 frames), the encoder takes 51 ms on the
NPU and 65 on the CPU, but the decoder 12 ms a token on the NPU and 5.3
on the CPU: its 37 segments a token go between the NPU and the CPU for 19
layer norms and 6 GELUs, which the NPU does not take, its 12 attentions
(cross attention of one row of `q`, and self attention of keys from the
CPU), and its logits, of 51865 rows.

Done: layer norms of rows up to 512 on the cores, `f32` weights and all:
`x` less its mean through the RMS norm's code, by the high `bf16` parts of
`w` and by the low ones, which add up with `b`. The decoder runs in 19
segments rather than 37, and a token takes 9.9 ms rather than 12: 6.2 in
the NPU's segments, each now longer by its operations of 10 to 20 µs, 2.8
in the logits on the CPU, and 0.8 in attention and GELU. The code of the
cores' programs is full: 96 bytes are left in the largest, with timing
and `bf16` activations.

Done: each session's programs take only the kernels its commands name,
after the routines, which commands find where they are whatever kernels
follow. With timing and `bf16` activations, the cores' program has 960
bytes left for SmolLM2 and 1216 for Whisper, not 96, and SmolLM2's
partners drop the attention over all rows.

On this NPU the decoder of a token is bound by its operations, not its
42 MB of weights (1.3 ms): about 100 a token, with the biases on their
own. Even in one segment, with biases in their GEMMs and logits on the
NPU, it would take about 5 ms, as the CPU does.

1. The decoder's operations fewer: biases and layer norms in the GEMMs
   before and after them, which takes room from other code first.
2. GELU and the biases in the GEMMs that come before them.
3. Attention's stream of `k` and `v` in `bf16`, from the products that
   write them.

## 6. Memory shared with the GPU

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
| Linux, AMD XDNA and Radeon | The pool as a DMA-BUF (`PRIME_HANDLE_TO_FD`); or host memory of the process, as a buffer of the user's (`amdxdna_drm_va_tbl`) | `External(Dma)`, or `HostAllocation` | Works: the pool as a DMA-BUF, which RADV imports (kernel 7.0, blade 0.9) |
| Linux, Intel NPU and GPU | DMA-BUF of its `accel` driver | `External(Dma)` | The pool as a DMA-BUF, which maps the session's values; not tried with a GPU |
| macOS, Neural Engine and Apple GPU | Its IOSurfaces, which hold `fp16` in rows of its own | A buffer over the surface's memory | `External` is not implemented for Metal; `npu` copies `f32` in and out today |
| Windows | None: no backend there | `Win32` handles | With a backend, shared heaps of D3D12 for the NPUs it shows as compute devices |

Done: `Session::export` gives the pool as a DMA-BUF, with the offsets of
values. On this machine, blade imported it on the Radeon 780M (RADV), a
copy of the GPU wrote `x` in it, the NPU took `x` by a matrix of 1536 rows
and 576 columns, and the GPU read `y` as the CPU computes it (measured,
4e-6 apart). Runs of an exported session end with their outputs in
memory: what the CPU or the NPU wrote reaches the GPU. The pool holds no
weights (matrices that only the NPU reads are not in it), but it holds
every value, tables of ropes, receipts and counts of time, not only what
the host sees.

Tried, to export only what the host sees: the pool in memory of the
process, its values that the host sees first, and a BO of the driver's
over their pages (`amdxdna_drm_va_tbl`), exported. The CPU maps that
DMA-BUF right, but the GPU read and wrote the pages a page off (measured,
RADV, Linux 7.0): a driver's export of such BOs to another device is not
to be trusted yet. A driver's own BO cannot wrap the pages of another
(EFAULT), so the values that the host sees would need a BO of their own,
which every transfer and pointer of the host then tells apart from the
pool.

1. Meganeura, not yet: buffers bound to values at their offsets, as its
   `bind_external_buffer` binds a whole import, and the copy where the
   import fails. Its bridge follows branch `coverage` of `npu`, not
   `main`: they meet first.
2. A graph of SmolLM2 across the GPU and the NPU, timed against each alone.
3. blade: `External` for Metal. `npu`: the Neural Engine's surfaces
   exported, with their layout.
4. Intel, then Windows as its backend comes.

For SmolLM2 a value is 1 MB, so copies are not what it saves: it lets each
device take the operations it is best at. Whether this GPU beats the CPU at
attention of this size is not measured.

## 7. Placement by estimates

Done: sessions place nodes on the NPU or the CPU by estimates of both
(measured on this machine). For the NPU: 150 us a segment, 15 us an
operation, and the longest stream of a core at 4.1 GB/s or its products at
350 G multiply-adds a second. For the CPU: weights at 25 GB/s and products
at 155 G multiply-adds a second, attention at 50 G, and 0.5 to 1 ns a
value of other operations. Values that go between the two count at 20
GB/s. A second of the CPU counts 1.25 of the NPU (`cpu_weight`): the NPU
leaves the CPU free. Lowering takes a set of nodes to leave to the CPU,
which every fusion respects; segments go to the CPU one at a time, each if
the estimate of the run drops, or the CPU takes all.

| | NPU, estimated | measured | CPU, estimated | measured |
|---|---|---|---|---|
| SmolLM2 `int8`, a token | 6.8 ms | 6.8 | 7.0 | 6.4 |
| SmolLM2 `int8`, 5 tokens of prompt | 26 | 32 | 16 | 19 |
| SmolLM2 `int8`, 561 tokens of prompt | 293 | 250 | 558 | 546 |
| Whisper base, encoder, 1500 frames, `bf16` | 226 | 260 | 527 | 462 |
| Whisper base, decoder, a token | 8.9 | 9.9 | 5.6 | 5.3 |

So the CPU takes SmolLM2's short prompts (19 ms rather than 32) and
Whisper's decoder (5 ms a token rather than 9.9), and the NPU the rest.
The search takes 1 ms for SmolLM2 and 20 to 40 for Whisper's encoder.

Done: biases of GEMMs on AIE2 in their products, which stream to the cores'
memory once and add to the products of each token. A task streams three
inputs at most, so a product with a bias takes neither a norm nor a
residual, and goes alone. Whisper base's encoder takes 364 ms rather than
380, 246 rather than 260 in `bf16`. Each session's programs take only its
kernels, so the test of their size takes those of a language model, and of
Whisper, not all.

## 8. Where Whisper's time goes

Whisper base on the 7840HS, by steps of sessions and the cores' counts of
cycles (ms):

| | `f32`, 1500 frames | `bf16`, 1500 | `f32`, 256 |
|---|---|---|---|
| NPU | 102 | 191 | 25, in 26 segments |
| attention on the CPU | 208 | | 7.6 |
| layer norms, adds, GELU on the CPU | 46 | 41 | 5.4 |
| the encoder | 345 | 227 | 42 |

Of the NPU's 191 ms in `bf16`, GEMMs took 70 and full attention about
110, on partners while their cores waited. A core and its partner now
take 128 queries of a head together, the core half of their tiles, from
one stream of keys and values: the encoder takes 172 ms. Cores have room
for the kernel only in programs of few others: `core::fits` checks, and
partners take it alone otherwise.

GELU went through `erf` in `f64` on the CPU, 24 ms: in `f32` steps that
vectorize, 8.

A lane-wise kernel of its own cannot beat the CPU on adds and norms of
1500 rows: outputs gather in memory tiles, a dozen operations for 3 MB,
and the CPU adds them in 0.4 ms. They pay only within GEMMs, before
(norms) and after (biases, residuals, functions), which takes a fourth
input, or vectors of a linear placed together in one: at most 20 ms of the
encoder.

The app transcribes questions of up to 5 s by an encoder of 256 frames,
in `f32`: 42 ms of 91. In `bf16`, its transcripts of the test clips are
the same, the encoder takes 32 ms, and 11.4 s of audio 539 ms, not 710.

1. Vectors of a linear placed together, as an input: norms before GEMMs,
   and residuals after their biases.
2. Graphs at random against the CPU, for lowering as it generalizes.
3. Estimates of products of few tokens on the CPU, which take twice as long
   as the stream of their weights.

## 8. Intel NPU 4

Numbers of 2026-12-18 on a Core Ultra 5 226V (Lunar Lake, 5 tiles), measured.
All of a model but the gather of embeddings is one inference.

| SmolLM2-135M | Prompt of 575 tokens | Tokens/s over 300 tokens: from a short prompt, after that one |
|---|---|---|
| NPU `bf16` | 0.17 s | 215-221, 220-224 |
| NPU `int8` | 0.21 s | 325, 311-324 |
| NPU `P4` | 0.20 s | 467, 441 |
| CPU `bf16` | 1.12 s | 63 after that one |
| CPU `int8` | 1.12 s | 83 after that one |

Qwen3 1.7B, as graphs of the same kind with norms of queries and keys, after
a prompt of 11 tokens: 22.8 tokens/s in `bf16`, 41.1 in `int8` and 65-69 in
`P4`, where the CPU makes 13.4 and 21.2 of the first two.

Weights bound tokens: both DMA engines bring 85 GB/s, so the 269 MB of
SmolLM2 in `bf16` take 3.2 ms of the 4.5 of a token, and the 3.4 GB of Qwen3
take 40 of 44. In `int8`, half of that, and in `P4` a quarter. Logits are off by 0.3-2% of their
norm: the same rounding of activations on the CPU gives 0.3-0.6%, and the
rest is that of keys, values and scores in `bf16` (estimated). A product of 16
rows or more takes the DPU of a tile 430-460 multiply-adds a ns; a step of
the schedule costs about 0.4 µs.

1. **Weights of 4 bits** are `DType::P4`, what the DPU takes integer weights
   against float activations as: indices of a palette of 16 values, with a
   scale for each output channel. One palette for a matrix does as well as
   one for each 256 channels. Rounded to it by GPTQ (`quantize_p4` with the
   moments of inputs over 24,576 tokens), all matrices of Qwen3 1.7B cost
   5.9% ± 2.4 of perplexity (wikitext-2, 4096 tokens; divergence of 0.13
   from `bf16`, where `int8` has 0.005), the same on the NPU as on the CPU,
   and SmolLM2-135M 24% ± 3. Values rounded alone cost SmolLM2 579%, and the
   IR's `Q4` cost it 27%: its scale and zero point for each block of 32
   columns fit neither the palette nor the weights tables. A second product
   by 2 bits more brought both models within 3% (divergence 0.03), at three
   eighths of the bytes of `bf16`: a plane of its own, not made yet. The
   assistant rounds a layer at a time (`--quantize`), each by its inputs as
   the rounded layers before it make them, which costs Qwen3 2.9% ± 2.3
   with its embeddings in 4 bits too, where all layers at once cost 6.8%.
2. **Products of several rows by `int8`** take the DPU twice, which makes
   prompts a fifth slower than with `bf16` weights. One pass over the input
   next to 16 times itself would do, by one palette for both halves, but that
   covers -136 to 119.
3. **More operations**: layer norms, GELU by `erf`, full attention and
   windows, and convolutions, for Whisper's encoder; gathers, for the host to
   have nothing to do.
4. **Products by the cache** take all of its 1024 rows, however few a token
   sees, where softmax takes only those. Schedules for some lengths of the
   cache would spare the rest.
