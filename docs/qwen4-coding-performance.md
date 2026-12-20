# Qwen4 coding performance on M1 Pro

The biggest gain came from keeping a reusable checkpoint when the end of a
long prompt changes. Two one-character edits averaged **0.964 s per reply**
after tuning, down from **20.883 s**. That 21.7× result applies to those
short replies with a shared prefix. Warm generation on a separate coding
prompt rose from 26.13 to 27.38 tokens/s, about 5%. We did not reproduce
a tenfold increase in generation speed.

## Test conditions

- Baseline was commit `826dbcb` in [50lo/moeshift](https://github.com/50lo/moeshift),
  using the original local preset. No upstream checkout was measured.
- Release build, Metal, 32 GB M1 Pro, Qwen4-35B-A3B GSQ-RCO IQ3_XXS,
  packed SSD experts, one inference slot, no MTP. Both builds used the same
  existing GGUF shards and expert files. No model edits or downloads.
- Context stayed at 65,536 tokens with Q8_0 keys and values, one checkpoint,
  a 3,072-token batch limit and eight CPU threads. The target was under
  11 GB of app memory.
- Requests used temperature zero, seed 123 and thinking disabled. The edit
  test used prompt caching. The separate throughput tests disabled it.

## What worked

### Keep the checkpoint before the edit

The original server found a 99.9% prefix match but processed all 7,828
tokens again. Its only recurrent checkpoint covered 7,824 tokens, including
the changed operand. Restoring that state would have reused the wrong value.

[Server checkpoint selection](../tools/server/server-context.cpp) now
leaves 16 tokens for the chat suffix and recent edits. It prefers the latest
user boundary if it falls within the preceding checkpoint spacing and avoids
splits for snapshots that would immediately be replaced. This applies to
streamed Qwen4-35B-A3B text prompts over 64 tokens with one checkpoint,
prompt caching enabled and no draft context. The change works independently
of pipeline mode 2. Other checkpoint configurations keep their existing policy.

| Request | Baseline wall time | Tuned wall time | Tuned cached / processed |
|---|---:|---:|---:|
| First request including worker load | 25.321 s | 25.092 s | 0 / 7,828 |
| Change 5 to 7 | 21.048 s | 0.967 s | 7,812 / 16 |
| Change 7 to 9 | 20.717 s | 0.960 s | 7,812 / 16 |

Each row represents one request per build. The baseline reused zero tokens.
Both builds returned 41, 43 and 45 on the first answer line. A separate
480-token check changed the last operand and then an earlier declaration.
The server reused 464 tokens for the first edit and zero for the second.
The answers changed from 35 to 37 to 25 as expected.

### Reuse expert data and limit duplicate conversation state

Change only these fields in the existing model's `env` object. See the
[configuration guide](../configs/README.md#repeated-coding-requests-on-a-32-gb-mac)
for the other settings.

| JSON field | Original | Tuned | Effect |
|---|---:|---:|---|
| `LLAMA_MOE_PREFILL_PIPELINE` | 1 | 2 | Use cached descriptor reads in both phases and overlap full-layer reads from 256 tokens instead of 1,024. |
| `LLAMA_MOE_PROTECTED_SLOTS` | 6 | 60 | Add about 2.55 GB of expert slots across 40 layers. |
| `LLAMA_MOE_PREFETCH_READ` | 2 | 0 | Skip the lookahead projection and read missing experts on demand. Keep lookahead enabled at depth 3 for the window layout. |

[Mode 2](../src/llama-moe-slot.cpp) lets macOS reclaim clean expert pages
and avoids accumulating mapped expert pages in the worker. The
[worker](../tools/server/server-les.cpp) also disables the separate 8 GiB
archive of earlier conversations for this profile. The live slot and its
checkpoint remain available. Switching conversations can require full
prefill. Restoring the original three values and restarting reverses the
configuration changes. The checkpoint and Metal changes are in the binary.

### Use existing Qwen4 kernels on M1 Pro

Enabled the existing [wider quantized expert projections](../ggml/src/ggml-metal/ggml-metal-device.cpp)
and [fused hyper-connection projection and mixing](../ggml/src/ggml-metal/ggml-metal-ops.cpp)
for M1 Pro as well as M4 Pro. The Qwen4 operation and shape checks remain.
The table compares the complete changes. The runs did not isolate each
kernel or cache setting.

| Uncached coding prompt | Original | Tuned |
|---|---:|---:|
| 556 input tokens, prompt time | 2.399 s | 1.682 s |
| 192 generated tokens, decode | 26.13 tokens/s | 27.38 tokens/s |
| 1,942 input tokens, prompt time | 4.855 s | 4.795 s |
| 64 generated tokens, decode | 25.26 tokens/s | 25.15 tokens/s |

These are medians of three requests per case on a loaded worker, with a
warmup before the 556-token series. Reply hashes matched across builds for
both cases. The requests appended the first 1,800 or 6,500 characters of
`src/llama-moe-protected-cache.h` (repeat the file as needed) to this text
followed by two newlines.

> Review this C++ cache implementation. Explain its complexity and write a complete Python implementation with tests for eviction, ties and numeric decay.

## What did not help or remains uncertain

- A trial four-row Q6_K output projection passed the numerical check but
  measured 27.22 tokens/s against 27.31 before it. It was removed.
- A 32-token tail restored the prefix but left more work per edit. A later
  trial with 16 tokens reduced processing for a 594-token request from
  1.34 s to 0.83 s. Other changes landed between trials. A 64-token
  full-layer read threshold was also tried. The final threshold is 256
  to avoid loading every expert for small batches. Its optimum is unproven.
- The first long request and the 1,942-token uncached case barely changed.
  Earlier edits can still invalidate the checkpoint. Batch boundaries can
  affect rounding and generated text even at temperature zero.
- Other model implementations were left in place. No measured Qwen4 cost
  justified removing them. Programming and math quality were not evaluated
  on a broad suite. No weights, routing decisions or precision were pruned.

## Reproduce and continue

From the checkout, reuse the installed configuration and prepared files.
Start a fresh server for each build and keep the client script identical.

```sh
./build/bin/moeshift --config "$HOME/.config/moeshift/config.json"
```

In another terminal, run the [edit benchmark](../benchmarks/qwen4-edits.py).
Omit `--require-reuse` on the baseline. The client sends local source files
to the running localhost server and checks the first answer line.

```sh
python3 benchmarks/qwen4-edits.py --require-reuse
python3 benchmarks/qwen4-edits.py --copies 8 --require-reuse
```

The eight-copy stress test processed 62,246 tokens in about four minutes
and reused 62,230 on both edits. Replies took 1.239 and 1.246 seconds.
This was a capacity check with repeated code. Other tests ran during part
of prefill, so use a quiet machine for timing comparisons.

The sum of router and worker lifetime peak physical footprints was **4.80 GB**
using macOS `proc_pid_rusage`. Combined RSS sampled every 50 ms peaked at
4.73 GB. The session included 192-token generation after context growth.
These measurements exclude the system file cache and provide no hard cap.

Thirteen focused tests passed, covering Metal, expert slots, SSD reads,
context growth, recurrent reset, indexer keys and tokenizers. Synthetic
CPU and Metal checks passed for Llama, Qwen3 MoE and Mamba. Both baseline
and tuned builds logged smaller-than-expected compute buffers at shutdown.

## 128K sparse-attention prototype

On the same M1 Pro, each Release Metal build processed a 127,051-token
prompt and generated 512 tokens in a 131,072-token window. The prompt repeats
the user text from [the long benchmark](../benchmarks/long.json) 21 times.
The temporary configuration used 60 protected slots, pipeline mode 2, one
checkpoint, Q8_0 KV, 3,072-token batches and zero lookahead reads. Each row
is one run on a fresh worker after a short warmup.

| Build | Cold prefill | Decode | Warm append prefill | Peak physical footprint |
|---|---:|---:|---:|---:|
| Baseline at `9de8e77` | 466.99 s | 17.53 tok/s | 2.99 s | 5.65 GB |
| Metal polling change | 463.40 s | 17.60 tok/s | 2.98 s | 5.62 GB |
| Block-level sparse attention | 377.37 s | 17.82 tok/s | 2.83 s | 5.61 GB |
| Combined | 377.15 s | 17.94 tok/s | 2.81 s | 5.58 GB |

The [block selector and compact attention mask](les/adaptive-prefill.md)
account for nearly all of the 89.84 s prefill reduction. The Metal handoff
reads the timeout clock every 64 unsuccessful mailbox polls and preserves
the existing routing and completion checks. Its decode difference in
isolation was 0.35% in this run.

On the warm append, every build reused 127,035 tokens and processed 550.
Cold and warm reply hashes matched across all four builds. The Metal
test compared selected cell sets and required bit-identical attention
outputs up to 131,072 cache cells. The combined result is still above
the 235 s cold prefill target and below the 33.55 tok/s decode target.

## Coding-agent probes

- On a two-read Pi fixture, requesting 180-line ranges cut tool-round
  prefill from 54.1 s to 19.8 s. Both runs reached the same correct answer.
- At 6K input tokens, 60 to 120 protected slots raised mean decode from
  27.67 to 28.79 tok/s across two runs per setting. At 144 slots it was
  28.77 tok/s. Enabling two lookahead reads at 120 slots yielded 27.81 tok/s.

## Single-token decode

With the same 128K configuration, caching four-token indexer keys and using
the existing block selector for long single-query rows raised decode from
**17.72 to 23.27 tok/s** on the fixed 127,051-token prompt. This was one
512-token generation per build on a fresh worker. Prefill varied by several
seconds and showed no clear improvement. Both targets remain unmet.

| Build | Cold prefill | Decode | Warm append prefill | Peak physical footprint |
|---|---:|---:|---:|---:|
| Fresh baseline at `4dc7553` | 379.29 s | 17.72 tok/s | 2.84 s | 5.59 GB |
| Indexer cache | 376.14 s | 20.37 tok/s | 2.82 s | 5.77 GB |
| Cache and block selector | 381.86 s | 23.27 tok/s | 2.85 s | 5.78 GB |

All three runs reused 127,035 tokens and processed 550 for the append.
Replaying the identical append reused 127,565 and processed 20. The cold
reply and both warm replies matched their respective baseline SHA-256
hashes. All builds logged smaller compute buffers than expected at shutdown.

### Warm continuations

Each prompt used the same long benchmark text and ended with the same
instructions. The shorter prompts prepended a partial copy to one or ten
full copies. After the initial 512-token reply, the user asked for a detailed
reproducibility checklist. Each pair below shows server milliseconds per
generated token for the append and its replay, 256 tokens each. Occupancy
includes the cached prefix and new input before generation. Peak GB sums
the router and worker lifetime peak physical footprints in decimal units.

| Occupied tokens | Baseline ms/token | Cache and selector ms/token | Peak GB before / after |
|---:|---:|---:|---:|
| 8,362 | 37.53 / 37.35 | 36.62 / 36.74 | 4.14 / 4.31 |
| 64,151 | 46.00 / 44.87 | 38.58 / 39.20 | 4.80 / 4.92 |
| 127,585 | 58.42 / 56.23 | 43.07 / 42.50 | 5.59 / 5.78 |

For each size, the cold and warm replies matched between builds. The 8K
difference is small enough that more runs would be needed to establish a
speedup there.

### Baseline profile

Median milliseconds per generated token on a separate replay of the same
continuation, with the 128K window held fixed throughout.

| Occupied tokens | Pool, norm and RoPE | Score and expand | Top-k | Flash attention | Expert compute | Exposed reader wait |
|---:|---:|---:|---:|---:|---:|---:|
| 8,362 | 0.59 | 0.15 | 1.16 | 1.50 | 10.18 | 0.83 |
| 64,151 | 3.20 | 0.43 | 4.86 | 1.61 | 10.09 | 0.83 |
| 127,585 | 6.31 | 0.97 | 9.69 | 1.89 | 9.91 | 1.09 |

Temporary Metal timestamp probes measured 61 steps per length. Pooling
includes interleaved query normalization and rotation. Expert compute
includes resident and late projections and the interleaved shared work.
Separating encoders changes scheduling, so these estimates cannot be added
to reconstruct wall time. For 186 other steps per length, the original
encoders stayed intact. Each layer contributed only the time from the end
of ready GPU work to demand-read completion if the reader finished later.
This estimates the unhidden part of reader latency. Throughput measurements
excluded the profiled replay.

Pooling and sorting accounted for most of the increase with context length.
The [indexer cache](les/adaptive-prefill.md#qwen4-35b-a3b-on-apple-silicon)
retains the FP32 result after RoPE. The single-query Metal test compared
those keys bit for bit and checked all 2,051 selected cells against a full
rebuild and sort, including partial tails and an all-tied cutoff.

## Mac mini M1 16 GB, 128K

The [128K harness](../benchmarks/README.md#qwen4-128k-measurement) sends the
same 127,051-token prompt to a 16 GB Mac mini with a base M1 and asks for
512 tokens at temperature zero with seed 123 and thinking disabled. Each row
is one uncached request on a fresh worker with no warmup. All rows used the
same GGUF shards and expert files and the same configuration: a
131,072-token window, Q8_0 keys and values, one checkpoint, 3,072-token
batches, eight threads, 60 protected slots, pipeline mode 2, zero lookahead
reads, GPU keepalive on and no MTP. The reports are in
[benchmarks/results](../benchmarks/results/).

| Build | Cold prefill | Decode | Peak physical footprint | Swap after |
|---|---:|---:|---:|---:|
| Prebuilt `9de8e77` | 959.47 s (132.4 tok/s) | 9.55 tok/s | 5.48 GB | 1.36 GB |
| Source build at `3a978ae`, run 1 | 811.16 s (156.6 tok/s) | 12.98 tok/s | 5.66 GB | 0 |
| Source build at `3a978ae`, run 2 | 791.82 s (160.5 tok/s) | 12.84 tok/s | 5.66 GB | 0 |

Peak physical footprint sums the router and worker lifetime peaks from macOS
`proc_pid_rusage` in decimal GB. Swap was zero before every run. The
prebuilt run ended with 1.36 GB of swap in use and both source runs ended
with none, so the machine was under more memory pressure during the older
run. One run per build under different pressure does not establish the
size of the difference between the builds. The two source runs differ by
2.4% in prefill and 1.1% in decode and returned the same reply SHA-256.
The prebuilt report did not record a reply hash.

MoEShift's own footprint leaves room on this machine, but the system file
cache and other applications share the remaining memory. Raising the
protected slots adds about 47 MB per slot. Check swap after any run that
changes them.

### Decode profile

Temporary timestamp probes on the baseline, one run per context length,
show where a generated token goes once the first 200 tokens have filled the
decode windows.

| Prompt tokens | Per token | GPU busy | Host between tokens |
|---:|---:|---:|---:|
| 6,071 | about 64.5 ms | 58 ms | 1.0 ms |
| 127,051 | about 71.4 ms | 64 ms | 2.1 to 2.4 ms |

- A token reads about 2.24 GB of weights: 0.46 GB of attention projections,
  the 0.42 GB Q6_K output matrix, 0.39 GB of routed experts, 0.36 GB of
  hyper-connection projections and smaller tensors. The large projections
  reach 53 to 61 GB/s when measured alone, so memory bandwidth sets most
  of the GPU time on this chip.
- Two consecutive command buffers leave the GPU idle for 35 to 45 µs however
  they are submitted. With one buffer per layer that is about 1.5 ms per
  token, the most that merging layers into fewer buffers could save.
- At 128K the graph inputs take about 1.5 ms per token on the host, against
  0.09 ms for building the graph.
- The first tokens of a reply are slow because every window starts empty.
  The first 64 tokens at 128K needed 3,724 expert reads, most of them from
  the SSD at 1.4 to 3.4 ms, and took 101 ms per token. In steady state with
  60 protected slots, 74% of the reads are copies from the file cache at
  0.16 to 0.25 ms. Over a 512-token reply the cold start costs about 2.8 s
  of 39.5 s.

### Skip the missing phase of a resident layer

With a hit table and one row, the decode encoder now waits for the slot list
before it encodes the rest of a layer. When Metal resolved all eight experts
itself, the layer has no demand read to wait for, skips the missing-phase
projections and activation, and the reduction reads zeros from a fixed
region. A layer with a missing expert runs as before.

| Build | Protected slots | Cold prefill | Decode | Peak physical footprint | Swap after |
|---|---:|---:|---:|---:|---:|
| `3a978ae`, run 1 | 60 | 811.16 s | 12.98 tok/s | 5.66 GB | 0 |
| `3a978ae`, run 2 | 60 | 791.82 s | 12.84 tok/s | 5.66 GB | 0 |
| Resident skip, run 1 | 60 | 789.20 s | 12.97 tok/s | 5.66 GB | 0 |
| Resident skip, run 2 | 60 | 787.96 s | 12.98 tok/s | 5.66 GB | 0 |
| Resident skip | 120 | 789.00 s | 13.30 tok/s | 8.41 GB | 0 |

All five replies have the same SHA-256. Whole runs do not separate the
builds: after the first 200 tokens the server log gives 14.01 and 14.03 tok/s
with the change against 14.01 and 13.81 without. A temporary switch that
toggled the change every 64 tokens inside one 128K generation did. With the
change a token took 1.1 to 2.4 ms less at 60 slots, where 24 to 27 of the
40 layers were resident, and 0.6 to 2.0 ms less at 120 slots with 33 to 37
resident layers. That is 1% to 3%, less than the variation between runs.

Doubling the protected slots raised decode by 2.5% in one run and added
2.75 GB. The gain comes after the cold start: the first 100 tokens ran at
10.29 tok/s, and the tokens after the first 200 at 14.52 tok/s against 14.02.
