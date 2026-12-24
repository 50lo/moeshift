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
./build/bin/lode-server --config "$HOME/.config/lode/config.json"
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
context growth, recurrent reset, indexer keys and tokenizers. Both baseline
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

In a conversation on a full 128K window, follow-up replies now decode at
**13.01 to 13.29 tok/s**, up from 11.66 to 12.30, with unchanged replies.
Cold prefill and the first reply did not change, and the peak physical
footprint is 6.78 GB instead of 5.94 GB. A later change lets a short
[follow-up start its reply](#continue-from-the-live-state) after 1.4 to 2.7 s
instead of 4.1 to 7.3 s. The sections below give the baseline, the decode
profile, the changes and what did not help.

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

Lode's own footprint leaves room on this machine, but the system file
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

### Keep decode windows across prompts

The two layer buffers of a prompt share their allocation with the decode
windows, so every prompt cleared all windows and each reply of a conversation
started as cold as the first. A prompt that follows a reply now
[keeps the windows behind the layer buffers](les/adaptive-prefill.md#qwen4-35b-a3b-on-apple-silicon),
30 of 40 layers with 60 protected slots, with their slot tables and
protected scores. It copies experts from those windows instead of reading
them again. The first prompt, and a prompt from its second full-layer batch
on, release the windows as before.

`qwen4-128k.py --follow-ups` continues the conversation on the same worker
with prompt caching on: a short question, a 6,000-character paste and
another short question, each answered with 128 tokens. Before is the
`3a978ae` build. After has the resident skip and the kept windows. The
configuration is the one above.

| Turn | Prompt tokens | Prefill before | Prefill after | Decode before | Decode after |
|---:|---:|---:|---:|---:|---:|
| 1 | 127,051 | 788.22 s | 788.39 s | 13.18 tok/s | 13.30 tok/s |
| 2 | 549 | 7.64 s | 7.28 s | 12.30 tok/s | **13.01 tok/s** |
| 3 | 1,213 | 11.34 s | 11.38 s | 11.68 tok/s | **12.60 tok/s** |
| 4 | 165 | 4.25 s | 4.08 s | 11.66 tok/s | **13.29 tok/s** |

The first reply has 512 tokens. Follow-up replies decode 5.8%, 7.9% and
14.0% faster and all four replies keep their SHA-256. Peak physical
footprint rose from 5.94 to 6.78 GB: the kept windows now stay resident
while a follow-up batch uses its prompt buffers. About 600 MB was already
in swap before these runs, left by the second dropped version below. It did
not grow in any of them.

The same conversation on the 6,071-token prompt with a 256-token first
reply, two runs per build:

| Turn | Prompt tokens | Prefill before | Prefill after | Decode before | Decode after |
|---:|---:|---:|---:|---:|---:|
| 1 | 6,071 | 31.77 / 31.92 s | 31.86 / 31.92 s | 14.46 / 14.42 tok/s | 14.61 / 14.49 tok/s |
| 2 | 293 | 4.93 / 5.33 s | 4.96 / 5.00 s | 13.83 / 13.64 tok/s | 14.56 / 14.47 tok/s |
| 3 | 1,213 | 8.38 / 8.52 s | 8.41 / 8.38 s | 13.29 / 13.09 tok/s | 14.06 / 14.03 tok/s |
| 4 | 164 | 2.59 / 2.73 s | 2.59 / 2.54 s | 14.26 / 13.75 tok/s | 15.46 / 15.52 tok/s |
| 5 | 313 | 5.28 / 5.54 s | 5.03 / 5.09 s | 13.33 / 13.32 tok/s | 14.21 / 14.14 tok/s |
| 6 | 1,213 | 8.56 / 8.64 s | 8.53 / 8.46 s | 13.13 / 13.02 tok/s | 13.84 / 13.89 tok/s |

Follow-up decode is 5% to 13% faster, every reply matches its baseline hash
and the peak moved from 4.35 to 4.43 GB.

The single cold 128K request is unchanged within its variation: 786.26 s,
13.31 tok/s and 5.66 GB with the same reply hash.

Two other settings of the 128K conversation on the same build, one run each:

| Setting | Cold prefill | First reply | Follow-up prefill | Follow-up decode | Peak |
|---|---:|---:|---:|---:|---:|
| Mode 2, 60 slots | 788.39 s | 13.30 tok/s | 7.28, 11.38, 4.08 s | 13.01, 12.60, 13.29 tok/s | 6.78 GB |
| Mode 1, 60 slots | 769.50 s | 13.34 tok/s | 7.62, 10.93, 3.72 s | 13.65, 13.23, 13.93 tok/s | 6.79 GB |
| Mode 2, 120 slots | 783.70 s | 13.43 tok/s | 7.02, 11.28, 3.71 s | 14.11, 13.78, 13.75 tok/s | 9.60 GB |

All three return the same four replies. Mode 1 was 2.4% faster in cold
prefill (2.1% on the single request, 769.78 s) and about 5% faster in
follow-up decode. It reads full layers from 1,024 prompt tokens instead of
256 and keeps the
[archive of earlier conversations](../configs/README.md#repeated-coding-requests-on-a-32-gb-mac)
that mode 2 skips. These runs had one conversation and did not exercise the
archive. With 120 slots, follow-up decode is 3% to 9% above 60 slots for
2.8 GB more. Against the `3a978ae` build in its original setting, follow-up
decode improved by 11% to 19% with mode 1 and by 15% to 18% with 120 slots.

Other settings, one run each of a temporary four-turn script on the
6,071-token prompt. The three values are the follow-up replies:

| Setting | Decode before | Decode after | Peak before / after |
|---|---:|---:|---:|
| Pipeline mode 1 | 14.21, 14.40, 14.33 tok/s | 15.51, 14.84, 15.21 tok/s | 4.31 / 4.31 GB |
| Six protected slots, mode 1, two lookahead reads | 14.70, 14.54, 14.50 tok/s | 14.75, 14.54, 14.47 tok/s | 1.75 / 1.75 GB |
| MTP verification | 6.80, 7.27, 6.71 tok/s | 7.36, 7.61, 7.08 tok/s | 4.45 / 4.50 GB |

All replies matched their baseline hashes, also with a 6,214-token paste
that releases the windows at its second batch. The six-slot preset keeps 11
windows of 21 slots and gains nothing measurable.

Two earlier versions were dropped:

- Without copies in the full-layer reader, the two prompts of about 300
  tokens took 5.83 and 5.92 s in one run. The kept windows leave less memory
  for the file cache, so more of each full-layer read came from the SSD.
- Moving one layer buffer behind the windows kept 36 of 40 layers but added
  that buffer to the peak of the 6K conversation: 4.38 to 4.80 GB with 60
  protected slots, and 1.75 to 2.07 GB on the six-slot preset, which gained
  nothing. While its larger range also covered a cold 128K prompt with 120
  slots, that prefill took 1,015 s instead of 789 s and left 600 MB in swap.

Reports from uncommitted builds record `3a978ae` with `dirty` set. Their
`binary_sha256` starts with `f1af21ff` for the `3a978ae` build, `65cf94ce`
for the resident skip alone and `1da69e4d` for both changes.

`test-metal-moe-phases` compares the resident skip with the full reduction
for published, partly unresolved and unresolved experts.
`test-les-active-ranges` checks that a single prefix keeps its bytes when
the range grows or shrinks, which the kept windows rely on. The real-weight
measurements cover text input on this Mac.

### Continue from the live state

Every follow-up used to go back to the checkpoint before the last reply and
process that reply again, although the server had just generated it. Qwen4 has
recurrent layers that can't be rewound, but a request that repeats the whole
conversation does not need rewinding. It now
[continues from the live state](les/adaptive-prefill.md#qwen4-code-edits) and
processes only the new tokens.

The same conversations as above. At 6,071 tokens, two runs per build,
alternating in one session:

| Turn | Tokens before | Tokens after | Prefill before | Prefill after | Decode before | Decode after |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,071 | 6,071 | 32.16 / 32.09 s | 32.05 / 32.01 s | 13.79 / 13.68 tok/s | 13.73 / 13.74 tok/s |
| 2 | 293 | 22 | 5.45 / 5.54 s | **1.84 / 1.80 s** | 14.03 / 14.19 tok/s | 14.92 / 14.90 tok/s |
| 3 | 1,213 | 1,067 | 8.45 / 8.55 s | 7.74 / 7.71 s | 13.77 / 13.58 tok/s | 13.70 / 13.71 tok/s |
| 4 | 164 | 22 | 2.75 / 3.19 s | **0.98 / 0.97 s** | 15.28 / 14.67 tok/s | 14.86 / 14.90 tok/s |
| 5 | 313 | 22 | 5.39 / 5.60 s | **1.77 / 1.77 s** | 13.85 / 13.78 tok/s | 14.55 / 14.55 tok/s |
| 6 | 1,213 | 1,067 | 8.61 / 8.64 s | 7.82 / 7.84 s | 13.46 / 13.49 tok/s | 13.60 / 13.60 tok/s |

At 128K, one run per build, the earlier one before a restart of the Mac:

| Turn | Tokens before | Tokens after | Prefill before | Prefill after |
|---:|---:|---:|---:|---:|
| 1 | 127,051 | 127,051 | 788.39 s | 788.08 s |
| 2 | 549 | 22 | 7.28 s | **2.70 s** |
| 3 | 1,213 | 1,067 | 11.38 s | 10.37 s |
| 4 | 165 | 21 | 4.08 s | **1.36 s** |

The peak physical footprint was 6.62 GB at 128K and swap stayed at zero. The
first reply keeps its SHA-256. Later replies differ from the earlier build,
because the state now comes from generating the reply token by token and not
from processing it as a batch. Both round differently. In one comparison with
a full prefill, the probabilities of the next token differed by at most 0.015
after three follow-ups. Without any follow-up, the earlier build showed
differences up to 0.063 between a token it generated and the same position in
a fresh prompt.

The earlier build is `9a7cd17` (`binary_sha256` starts with `1da69e4d`), the
later one starts with `fb239bfe`. The 6K reports of the earlier build record
`dirty` because the checkout already had the change.
The real-weight measurements cover text input. The
[synthetic Qwen4 inference check](../tests/test-lode-inference.py)
compares live follow-ups with full prefill on CPU and Metal. MTP keeps
the checkpoint path.

### Save the checkpoint without splitting the prompt

A follow-up that continues from the live state was still split to place its
checkpoint, usually 16 tokens before the end. The short second batch loads its
experts for all 40 layers again. In the server logs of the 6,071-token
conversations above, the part after the split took 1.3 to 1.7 s:

| New tokens | Before the checkpoint | After it | Without a split |
|---:|---:|---:|---:|
| 22 | 0.42 to 0.46 s | 1.34 to 1.35 s | 0.97 s |
| 1,067 | 6.15 to 6.23 s | 1.56 to 1.61 s | not measured |

The coding agent sends such a request after every tool call. When the new
tokens fit in one batch, the server now saves the checkpoint from the live
state before them, and they stay in one batch. A request that has to rewind,
for example after a dropped reply, then repeats up to one batch and the
256-token checkpoint spacing instead of 16 tokens. Cold prompts, longer additions and prompts restored from a checkpoint
keep the split.

A conversation that went back to such a checkpoint gave the same replies as one
that never left the live state. With 165 new tokens both processed one batch,
and that reply and the next matched. With 629 new tokens the rewound request
keeps the split, and its reply matched a direct run of `4efa45e`, which splits
at the same place. The same 629 tokens in one batch gave a different text,
because batch boundaries change the rounding. Replies to follow-ups can
therefore differ from earlier builds.

The 6,071-token conversation with 256 tokens per reply, two runs per build in
mirrored order in one session, each at least six minutes after the previous
run. The values are means, with both runs in parentheses:

| Measure | `87fcb70` | `4efa45e` | Checkpoint from the live state |
|---|---:|---:|---:|
| Reading 22 new tokens, mean of three turns | 1.88 s (1.91, 1.85) | 1.86 s (1.82, 1.89) | **1.15 s** (1.17, 1.13) |
| Reading 1,067 new tokens, mean of two turns | 8.04 s (8.15, 7.93) | 7.93 s (7.89, 7.96) | **6.36 s** (6.37, 6.34) |
| Follow-up decode | 14.15 tok/s (14.07, 14.23) | 14.32 tok/s (14.34, 14.29) | 14.23 tok/s (14.20, 14.26) |
| Cold prompt | 32.26 s | 32.22 s | 32.23 s |
| Peak physical footprint | 4.43 GB | 4.43 GB | 4.43 GB |

Swap stayed at zero. Every build returned the same replies in both of its runs.
The replies of `87fcb70` and `4efa45e` are identical, so their decode rates
compare the same text: the fused recurrent gate of `4efa45e` is 1.2% faster
here. The four-row Q4_K kernel of that commit is limited to the M1 Pro. The
replies with the new checkpoint differ from the second turn on, so its decode
rate is not a like-for-like comparison. The `binary_sha256` of the three builds
starts with `96212466`, `91c3c174` and `a6dc5e42`. The reports record the
commit of the checkout, not of the binary. The
[coding-agent tasks](#coding-agent-tasks-with-these-changes) are below.

### Write tool calls back as the model wrote them

In a run of the coding-agent tasks on `4efa45e`, 6 of 25 follow-ups did not
continue from the live state. They added 12 to 19 tokens and read 210 to 476,
and all of them came after an `edit` call. The template puts each argument on
its own line after `<parameter=name>`. The parser took that newline as part of
the opening tag and then removed one more whitespace character from the value.
Text that starts with indentation lost a space, the next request no longer
matched the live state, and the server went back to its checkpoint. The edit
tool received the shortened text as well.

The parser now keeps the value when the opening tag already ends with a
newline. Other formats are unchanged. `test-chat-template --qwen4` writes calls
with indented, blank and tab-indented arguments back through the template and
fails on the earlier parser.

### Start a new conversation from its instructions

The first prompt of an agent conversation already saved a checkpoint between
the instructions and a short user message, but the next follow-up replaced it.
The server now keeps it, for 63 MiB. One run per case on a server that had
finished a three-turn conversation, with the tools and instructions of
`lode`:

| Instructions | Pipeline mode | Read before | Read after | Time before | Time after |
|---|---:|---:|---:|---:|---:|
| Agent only | 2 | 582 tokens | 30 tokens | 5.67 s | **1.33 s** |
| Agent and the `AGENTS.md` of this repository | 2 | 1,110 tokens | 30 tokens | 7.27 s | **1.29 s** |
| Agent only | 1 | 582 tokens | 30 tokens | 6.10 s | **1.04 s** |
| Agent and the `AGENTS.md` of this repository | 1 | 1,110 tokens | 30 tokens | 6.66 s | **1.05 s** |

The replies match a fresh server in all cases. The instructions contain the
working directory, so only conversations in the same project share them. The
coding-agent tasks use one directory each and do not show this gain. After a
switch to another project the first conversation reads its whole prompt and the
next one there reads 30 of 1,111 tokens. Both replies match a fresh server.

### Coding-agent tasks with these changes

The [five tasks](../benchmarks/README.md#coding-agent-tasks) with
`lode`, mode 2 and 60 protected slots, three runs per build, mixed in
one session with at least six minutes between runs. "With these changes" has the
live-state checkpoint, the instructions checkpoint and the exact tool calls:

| Measure | `4efa45e` | With these changes |
|---|---:|---:|
| Tasks passed | 15 of 15 | 15 of 15 |
| Reading per request | 4.62 s | **3.61 s** |
| Reading per run | 130 s | **107 s** |
| Follow-ups that went back to a checkpoint | 12 of 69 | **1 of 74** |
| Decode | 13.75 tok/s | 13.59 tok/s |
| Total time | 508 s (473 to 562) | 484 s (454 to 529) |

Reading per request fell by 22%. The total is 5% lower, less than the variation
between runs, which comes from the 4,730 to 5,721 tokens the model decides to
write. The third run used a build that also logs where two prompts diverge.

The one remaining case came after a long `write` call, and the whole reply was
read again in 7.7 s. Its cause was not found.

Three more runs with these changes used mode 1 and 120 protected slots. They
decoded at 14.68 tok/s, 8% above the same build with mode 2 and 60 slots, and
passed 14 of 15 tasks. In the failed one the model wrote a cache that breaks
ties between uses at the same clock time the wrong way. The total was 520 s (440 to
636), because the run with the failed task wrote 7,072 tokens. One of 75
follow-ups went back to a checkpoint, again after a long `write`.

Open points for this workload on the base M1:

- Find what differs when a long `write` call is sent back. A build that logs
  both token sequences at the first difference ran twice without a case.
- Measure [short-prompt expert read overlap](#short-prompt-ssd-overlap-on-the-m1-pro)
  on the base M1. Expert loading took about half of a short follow-up there.

### Settings for agent-sized conversations

The same 6,071-token conversation on the build with the live-state checkpoint.
The runs went in the order of the rows, at least six minutes apart:

| Setting | Follow-up decode | Reading 22 new tokens | Peak physical footprint |
|---|---:|---:|---:|
| Mode 2, 120 protected slots | 15.81 tok/s | 1.07 s | 7.27 GB |
| Mode 1, 60 slots | 15.39 tok/s | 0.93 s | 4.44 GB |
| Mode 2, 60 slots (control) | 15.12 tok/s | 0.99 s | 4.43 GB |
| Mode 1, 60 slots | 15.35 tok/s | 0.93 s | 4.44 GB |
| Mode 2, 120 protected slots | 15.84 tok/s | 1.06 s | 7.27 GB |

Against the control, 120 slots decode 4.7% faster for 2.84 GB more, and mode 1
decodes 1.6% faster. All runs return the same replies and swap stayed at zero.
Mode 1 maps the expert files, and clean mapped pages do not count towards the
physical footprint.

Both together, in a second series on the build that also keeps the instructions
checkpoint, decode at 15.94 and 15.82 tok/s and read 22 tokens in 0.92 and
0.95 s, with a peak of 7.27 GB. The control between them gave 14.84 tok/s and
1.01 s, so the two settings add 7.0% to decode here.

Compare only runs of the same series. The control setting gave 14.20 and 14.26
tok/s about an hour earlier with the same binary and the same replies, 6% less.
The cause was not established.

In a short follow-up, loading experts takes 465 to 572 ms of 1.05 to 1.15 s. The
22 tokens need about 62 different experts per layer, 2.6 to 2.9 GiB in total,
and the GPU waits for them in every layer. Eight reader threads instead of four
did not help: 0.99 and 1.03 s, against 1.01 s for a control run between them.

### Not helpful on the base M1

One 512-token run each on the 6,071-token prompt, where repeated baseline
runs gave 13.66 to 14.95 tok/s:

| Change | Decode | Baseline in the same series |
|---|---:|---:|
| Fused hyper-connection kernel | 14.39 tok/s | 14.37 tok/s |
| Wide expert kernel | 14.44 tok/s | 14.37 tok/s |
| Both kernels | 14.51 tok/s | 14.37 tok/s |
| GPU keepalive off | 14.06 tok/s | 13.66 and 14.48 tok/s |
| Four threads | 14.23 tok/s | 13.66 and 14.48 tok/s |
| Two lookahead reads | 14.18 tok/s | 13.66 and 14.48 tok/s |
| Pipeline mode 1 | 14.88 tok/s | 14.95 tok/s |
| 150 protected slots (7.42 GB) | 14.89 tok/s | 14.95 tok/s |
| Uncached reads for decode misses | 14.08 tok/s | 14.87 tok/s |
| MTP verification | 7.79 tok/s | 14.58 tok/s |

The fused hyper-connection kernel and eight-row expert kernels were measured
again in place and are now part of the
[expert kernel settings for the base M1](#expert-kernel-settings-for-the-base-m1).

Uncached reads lose the file-cache copies that serve most steady-state
misses. Requantizing the output matrix or the projections would cut the
bytes read per token, but it changes the model and its quality was not
evaluated, so no weights were changed.

### Decode time per weight class on the base M1

Measured in place, the dense projections of a decode step already run at the
memory limit of this chip, about 61 GB/s. The routed experts do not: they take
11.6 ms per token for 0.38 GB, 33 GB/s. Another 13 ms per token reads no
weights. This is measurement
[P5](reports/Qwen4%20coding%20performance%20next%20experiments.md#p5-effective-gbs-per-weight-class-timed-in-place)
for the base M1 at `b7d9365`. This per-weight-class profile was run on the
base M1 only.

**Method.** A temporary build encodes the kernels of one weight class twice in
the unchanged decode pass. The second copy writes to scratch memory and reads
the weights of the same class half the layers away, so no cache still holds
them. The replies stay the same, and the class time is the mean difference in
GPU busy time per token against unmodified requests in the same server. Each
request is the 39-token code prompt with its 333-token reply at temperature
zero, mode 2, 60 protected slots. Unmodified requests gave 55.6 to 56.1 ms of
GPU busy time per token and 13.8 to 14.7 ms of GPU idle time between command
buffers, at 14.0 to 14.2 tok/s. The standard error of a class time is 0.02 to
0.05 ms. Three encodings cost twice the time of two (6.61 against 6.72 ms per
copy for the expert gate and up products), and all classes together cost
42.7 ms against 43.8 ms for the sum of the rows.

A decode step reads 2.29 GB of weights in 685 products. "Above the floor" is
the time beyond reading the bytes at 61 GB/s.

| Weight class | Products | Read per token | GPU time | Rate | Above the floor |
|---|---:|---:|---:|---:|---:|
| Output matrix, Q6_K | 1 | 417 MB | 6.86 ms | 60.8 GB/s | 0.0 ms |
| Recurrent input, Q5_K, IQ4_XS, Q4_K | 30 | 461 MB | 7.90 ms | 58.3 GB/s | 0.3 ms |
| Recurrent output, Q5_K, Q6_K, IQ4_XS, Q4_K | 30 | 172 MB | 3.01 ms | 57.2 GB/s | 0.2 ms |
| Attention output, Q5_K, Q4_K, Q6_K | 10 | 56 MB | 0.90 ms | 61.9 GB/s | 0.0 ms |
| Attention query, IQ4_XS, Q5_K, Q4_K | 10 | 98 MB | 1.56 ms | 62.7 GB/s | 0.0 ms |
| Attention keys and values, indexer, BF16 | 40 | 68 MB | 1.08 ms | 63.1 GB/s | 0.0 ms |
| Hyper-connection down and inject, Q8_0 | 80 | 181 MB | 3.02 ms | 59.9 GB/s | 0.1 ms |
| Hyper-connection up, Q8_0 | 80 | 178 MB | 2.96 ms | 60.2 GB/s | 0.0 ms |
| Router, F32 | 40 | 84 MB | 1.44 ms | 58.4 GB/s | 0.1 ms |
| Shared expert, Q8_0 | 120 | 134 MB | 2.76 ms | 48.4 GB/s | 0.6 ms |
| **Routed experts, gate and up** | 80 | 242 MB | **6.72 ms** | **36.0 GB/s** | **2.8 ms** |
| **Routed experts, down** | 40 | 136 MB | **4.89 ms** | **27.9 GB/s** | **2.7 ms** |
| PLE and output hyper-connection, BF16 | 4 | 50 MB | 0.6 to 0.9 ms | | 0.0 ms |
| Small BF16 and F32 products | 120 | 14 MB | 0.1 ms | | 0.0 ms |
| **All weight products** | 685 | 2.29 GB | 42.7 to 43.8 ms | | 6.2 ms |

A routed expert product is one projection for the eight experts of a layer.
By format:

| Expert products | Layers | Read per token | GPU time | Rate | Weights per second |
|---|---:|---:|---:|---:|---:|
| Gate and up, IQ3_S | 18 | 130 MB | 3.02 ms | 43.0 GB/s | 100 billion |
| Gate and up, IQ2_S | 9 | 48 MB | 1.63 ms | 29.6 GB/s | 93 billion |
| Gate and up, IQ2_XXS and IQ2_XS | 9 | 41 MB | 1.33 ms | 30.8 GB/s | 114 billion |
| Gate and up, IQ3_XXS and IQ1_M | 4 | 23 MB | 0.54 ms | 42.8 GB/s | 125 billion |
| Down, IQ3_S | 30 | 108 MB | 2.82 ms | 38.3 GB/s | 89 billion |
| Down, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS | 10 | 28 MB | 1.55 ms | 18.2 GB/s | 54 billion |

What the table says:

- Formats with 5.5 bits per weight or more run at the memory limit, 56 to 88
  billion weights per second. The 4-bit formats reach 97 to 108 billion at 55
  to 59 GB/s. The 2-bit and 3-bit expert formats stay at 89 to 125 billion
  weights per second, which is only 30 to 43 GB/s. There the arithmetic sets
  the time, and a product takes nearly the same time in every format.
- The last row is the exception. Those ten layers ran the general kernel on a
  512-column input, which keeps only 16 of the 32 lanes of a SIMD group busy.
  [The next section](#expert-kernel-settings-for-the-base-m1) fixes that.
- With the lane split, the missing phase of the experts costs 1.8 ms per
  token and the resident phase 9.4 ms. That matches the share of experts that
  are pending, so the thread groups that return early for the other experts
  cost nothing measurable.
- Timing a class alone misleads in both directions. A micro-benchmark gave
  30 to 58 GB/s for projections that run at 57 to 63 GB/s in place. Repeating
  the same small tensor in place gave up to 141 GB/s, because the second read
  comes from cache.

**What reads no weights.** 55.8 ms of GPU busy time minus 42.7 to 43.8 ms of
weight products leaves 12 to 13 ms per token. A decode pass has about 1,420
other graph nodes, 2,220 dispatches, 1,380 memory barriers and 121 compute
passes in 42 command buffers. Of the remainder:

- 2.8 ms is in 797 small kernels that could be repeated behind a memory
  barrier without changing the reply: normalization, activations, the gated
  sums, attention scoring and state reads. That is 3.5 µs each. The attention
  of the ten attention layers is 0.44 ms of it at this short context.
- About 1.2 ms is the 121 compute passes. Splitting every pass in two added
  0.84 ms for 81 more boundaries, about 10 µs each.
- About 9 ms was not split. It holds the recurrent state update of 30 layers,
  which reads and writes 126 MB of state per token and cannot be repeated,
  about 600 other small kernels, most of them elementwise and in place, and
  the fixed cost of the dispatches and barriers. One more serialized dispatch
  of a small kernel cost 1 to 4 µs, and 90 more concurrent ones cost nothing
  measurable.

### Expert kernel settings for the base M1

The routed experts are the one weight class that the measurement above found
below the memory limit, so
[E7](reports/Qwen4%20coding%20performance%20next%20experiments.md#e7-iq3-kernel-arithmetic-and-launch-settings-if-p5-finds-slow-kernels)
applies to them. Three changes to how their kernels are launched, and one
kernel that the M1 Pro already used, take 1.6 to 1.7 ms of GPU time off a
token on this machine. Decode rises by 2.1% on the 6,071-token conversation
and by 1.8% on the code prompt, and every reply stays the same. "Before" is
`b7d9365`.

**The changes.** None of them changes the arithmetic of a row.

1. Split lanes in the remaining 512-column down projections. Ten layers hold
   their experts in IQ3_XXS, IQ2_S, IQ2_XS or IQ2_XXS and ran the general
   kernel, which leaves 16 of the 32 lanes of a SIMD group without work on a
   512-column input. Their kernels now give the other 16 lanes the next rows,
   as the IQ3_S kernel already did. This applies on every device, except that
   the M1 Pro and M4 Pro keep their present kernel for IQ3_XXS and IQ2_S.
2. Eight rows per SIMD group instead of four in the expert projections of
   all five formats, on the base M1.
3. The IQ3_S grid table in threadgroup memory instead of constant memory, on
   the base M1.
4. The fused hyper-connection projection and mixing kernel of the M1 Pro and
   M4 Pro, on the base M1 as well.

**Measured alone.** 40 products of eight experts each, in milliseconds. Every
variant returns the same bits as the general kernel.

| Projection | Before | Lane split, four rows | Now |
|---|---:|---:|---:|
| Gate and up, IQ3_S | 3.91 | | 3.34 to 3.42 |
| Gate and up, IQ2_S | 3.93 | | 3.67 to 3.69 |
| Gate and up, IQ3_XXS | 3.37 | | 3.27 to 3.31 |
| Gate and up, IQ2_XS | 3.55 | | 3.32 |
| Gate and up, IQ2_XXS | 3.18 | | 3.07 to 3.08 |
| Down, IQ3_S | 4.25 | | 3.80 to 3.85 |
| Down, IQ2_S | 7.58 | 4.32 | 4.05 to 4.08 |
| Down, IQ3_XXS | 6.89 | 3.92 | 3.74 to 3.76 |
| Down, IQ2_XS | 7.44 | 4.19 | 3.74 to 3.76 |
| Down, IQ2_XXS | 6.61 | 3.78 | 3.47 to 3.54 |

**In place.** GPU busy time per token on the code prompt, with the probe
build of the previous section. Each value is the mean of three requests. The
first two rows are from one series and the others from a later one, in which
the lane split measured 55.21 and 55.23 ms.

| Expert and hyper-connection kernels | GPU busy per token |
|---|---:|
| Before | 55.83 to 55.96 ms |
| Lane split | 55.15 to 55.26 ms |
| and eight rows per SIMD group | 54.91 ms |
| and the IQ3_S grid in threadgroup memory | 54.43 and 54.57 ms |
| and the fused hyper-connection kernel | 54.24 and 54.25 ms |
| Lane split with the M1 Pro's kernels: eight rows, IQ3_S grid in constant memory, fused hyper-connection kernel | 54.69 and 54.75 ms |

The lane split took the down projections of the experts from 4.79 to 3.96 ms
per token. From these differences the routed experts now take about 10.2 ms
per token instead of 11.6 ms (estimate).

**End to end.** Three interleaved rounds per build in each series. A round is
the 6,071-token conversation with five follow-ups of 256 tokens, with decode
taken over its six replies, and the code prompt with its 333-token reply.
Mode 2, 60 protected slots, temperature zero. Medians, with the range of the
three rounds:

| Series | Build | Conversation decode | Code prompt decode |
|---|---|---:|---:|
| 1 | Before | 14.57 tok/s (14.54 to 14.62) | 13.77 tok/s (13.63 to 13.82) |
| 1 | Lane split | 14.66 tok/s (14.61 to 14.69) | 13.90 tok/s (13.76 to 13.90) |
| 2 | Before | 14.56 tok/s (14.53 to 14.57) | 13.76 tok/s (13.66 to 13.80) |
| 2 | Lane split | 14.68 tok/s (14.68 to 14.71) | 13.89 tok/s (13.87 to 13.91) |
| 2 | Lane split with the M1 Pro's kernels | 14.74 tok/s (14.74 to 14.78) | 13.96 tok/s (13.94 to 13.97) |
| 3 | Before | 14.55 tok/s (14.52 to 14.57) | 13.75 tok/s (13.58 to 13.79) |
| 3 | All four changes | **14.86 tok/s** (14.83 to 14.88) | **14.00 tok/s** (13.91 to 14.04) |

All 21 conversation runs return the same six replies and all 21 code runs the
same reply. Peak physical footprint was 4.35 to 4.39 GB in every run and swap
stayed at zero. The fused hyper-connection kernel also works during prefill:
the 6,071-token prompt was read in 31.16 to 31.20 s with all four changes
and in 31.17 to 31.19 s with the M1 Pro's kernels, against 31.63 to 31.70 s
before and 31.61 to 31.67 s with the lane split alone.

No part reaches the 1% of E7 alone. The lane split gave 0.6% and 0.8% on the
conversation and 0.9% on the code prompt. Together the parts give 2.1% and
1.8%, each is visible in place, and all are exact, so they are kept as one
change.

**Tried and not kept.**

- Grid tables in constant memory for IQ3_XXS, IQ2_XS and IQ2_XXS, which keep
  them in threadgroup memory: 9 to 21% slower alone.
- The grid in threadgroup memory for IQ2_S, whose table is 8 KB against 2 KB
  for IQ3_S: 4.33 against 3.93 ms at four rows and 3.73 against 3.65 ms at
  eight, for gate and up.
- Sixteen rows per SIMD group: 3.43 against 3.39 ms for IQ3_S gate and up,
  3.77 against 3.81 ms for IQ3_S down, and 1 to 5% slower than eight for the
  other formats.
- One, two and four SIMD groups per thread group for IQ3_S and IQ2_S: 3.92,
  3.90 and 3.89 ms for IQ3_S gate and up, no difference.
- The four-row Q4_K kernel of the M1 Pro added 0.25 ms of GPU time per token
  in place.
- Two rewrites of the IQ3_S inner loop (the sign through the sign bit of the
  activation, one 32-bit load per grid entry) were 7% slower alone and did
  not return the same bits. The shader library is compiled with Metal's
  default options, which allow fast math, so a rewrite of the arithmetic
  need not be exact.

**Checks.** `test-metal-moe-phases` compares the decode kernels of all five
formats with the general kernel bit for bit in both shapes, and the fused
hyper-connection kernel with the separate projection and mixing. On this
machine it runs the new variants, and it fails when the base M1 selection is
given the wrong kernel. All 23 native tests pass.

The M1 Pro conversation and code prompt results are [below](#expert-kernel-settings-on-the-m1-pro).
The M4 Pro, contexts near 128K, coding-agent tasks and Python checks remain
unmeasured for these changes. The IQ3_S grid in threadgroup memory and the
lane split for IQ3_XXS and IQ2_S down projections remain open on the M1 Pro.

This closes E7 for the base M1. Of the 54.2 ms of GPU time per token that
remain, about 32 ms are dense projections, nearly all at the memory limit,
about 10 ms are routed experts, which the arithmetic bounds, and 12 to 13 ms
read no weights.

### Expert kernel settings on the M1 Pro

The three commits through `4937df6` produced no measurable end-to-end speedup
over `1e34afc` on the 32 GB M1 Pro. The dispatch change on this GPU is the
lane split for IQ2_XS and IQ2_XXS down projections in two expert layers.

Both Release Metal builds used Qwen4-35B-A3B GSQ-RCO IQ3_XXS, a
196,608-token slot, Q8_0 KV, pipeline mode 2, 120 protected slots and zero
lookahead reads. Three pairs ran in before/after, after/before,
before/after order. Each round warmed a fresh worker, then ran a
6,071-token opening with five cached follow-ups and 256 generated tokens
per reply. A separate 5,551-token code prompt generated 512 tokens.
Conversation decode pools the six replies within each round. The table
reports the median across rounds for each build.

| Measure | `1e34afc` | `4937df6` | Change |
|---|---:|---:|---:|
| Conversation decode | 29.332 tok/s | 29.351 tok/s | +0.07% |
| Follow-up decode | 29.689 tok/s | 29.712 tok/s | +0.08% |
| Code prompt decode | 28.093 tok/s | 28.080 tok/s | −0.05% |
| Conversation opening prefill | 15.467 s | 15.386 s | −0.52% |
| Conversation total inference | 75.303 s | 75.270 s | −0.04% |
| Code prompt total inference | 32.275 s | 32.305 s | +0.09% |

Conversation decode changed by +0.31%, +0.28% and −1.38% across the three
pairs. Code decode changed by +2.19%, +0.53% and −0.80%. Request and reply
hashes, token counts and cache reuse matched in all six runs. Peak combined
router and worker footprint was 7.16–7.21 GB, and swap held at 404 MiB.
Both builds passed `test-metal-moe-phases` on the M1 Pro.

## M1 Pro follow-up measurements and next experiments

On a 32 GB M1 Pro, the resident-layer skip and retained decode windows
improved follow-up generation by 4.7% at 6K and 7.9% near 128K. Both
Release Metal builds used Qwen4-35B-A3B GSQ-RCO IQ3_XXS, Q8_0 KV, one
checkpoint, pipeline mode 2, 60 protected slots and zero lookahead reads.

| Initial prompt | Follow-up decode, `3a978ae` → `9a7cd17` | Follow-up inference, before → after | Peak physical footprint, before → after |
|---|---:|---:|---:|
| 6,071 tokens | 26.65 → 27.89 tok/s | 37.12 → 35.63 s | 4.27 → 4.35 GB |
| 127,051 tokens | 23.05 → 24.88 tok/s | 27.13 → 25.47 s | 5.96 → 6.79 GB |

The [follow-up harness](../benchmarks/README.md#qwen4-128k-measurement)
ran two conversations per build at 6K and one per build at 128K. Each
follow-up generated 128 tokens. Decode rates use total generated tokens
divided by total generation time. Follow-up inference time sums prefill
and generation for the later turns and averages across runs. All replies
matched their baseline hashes and system swap was zero. Cold prefill
changed from 15.57 to 15.36 s at 6K and from 372.58 to 369.04 s near 128K.

At 33 tok/s the decode budget is 30.3 ms per token. The measured 6K and
128K follow-ups take 35.8 and 40.2 ms per token, leaving gaps of 5.5 and
9.9 ms respectively. The 128K workload needs improvements in both
context-dependent work and work that runs for every token.

### Refresh the decode profile

The earlier M1 Pro stage profile predates pooled-key reuse, block selection
in decode and the two expert changes. Capture the first 32–64 tokens of a
follow-up and a steady stretch after 200 tokens in a longer reply. Compare
6K, near 64K and near 128K with the same build and settings. Time the
following separately.

- On the host, measure graph reuse and input setup, the per-layer embedding
  (PLE) history lookup and SSD row fetch, mask preparation, router handoffs,
  and logits readback and sampling.
- On Metal, separate the indexer dot products, cutoff, mask and attention
  from the recurrent projections and state update, hyper-connections,
  resident and missing expert phases, and vocabulary projection.
- On the critical path, count unresolved experts per layer and measure
  how long demand reads and command submission leave the GPU idle. Keep
  overlapped I/O and CPU work separate from exposed wait. Use the counters
  available on this device to distinguish bandwidth, occupancy and
  execution limits.

Compare candidates with instrumentation off using repeated fixed
conversations and a coding-agent trace. Record cold prefill, follow-up
turn time, median and tail token latency, peak router-plus-worker
footprint and swap. Use the existing 11 GB app footprint target. Compare
selected cells and reply hashes for changes intended to preserve results.

### Exact changes to try

1. **Read PLE predecessors directly for contiguous text.** PLE needs the
   previous two tokens, and the current history lookup walks all occupied
   cells on each step. An isolated traversal of synthetic contiguous
   caches on this M1 Pro took 0.073 ms at 6K, 0.425 ms near 64K and
   0.792 ms near 128K (100 timed iterations per size). Use direct reads
   when the attention cache has a verified position-to-slot mapping and
   keep the existing lookup for gaps, remapping and duplicate image
   positions. Time the separate fetch of up to 16 scattered PLE rows per
   token. If read latency is exposed, test row reuse or cached reads
   against the current bounded cache and uncached descriptor.
   [History lookup](../src/llama-kv-cache.cpp#L2668) ·
   [SSD row reader](../src/llama-ssd-rows.cpp#L125)

2. **Reduce input and attention-mask work on each append.** The
   contiguous indexer path updates the open pooled block during decode.
   It also writes the full cell-to-block mapping and block bias each step.
   Test retaining those inputs or deriving them from the valid prefix and
   tail. The Q8_0 decode graph constructs a dense mask before the sparse
   vector attention kernel skips masked rows. Test passing compact
   selected-tile information directly, with the same visible cells and
   accumulation order. Scope both paths to layouts with proven cache
   invariants and test restores and layout changes.
   [Indexer inputs](../src/llama-memory-hybrid-idx.cpp#L406) ·
   [Attention mask](../src/models/qwen4exp.cpp#L1027)

3. **Parallelize exact block selection if it still dominates at 128K.**
   The current Metal selector uses one threadgroup per query and four
   radix passes. Try a coarse histogram distributed across threadgroups,
   then refine the cutoff bucket and emit the selected cells. Time dot
   products and score reduction separately to see whether combining the
   four head scores and bias before writing results would help. Keep
   the exact 2,051-cell selection, tie order, visible tail and handling of
   mixed physical groups. Check whether the extra dispatches pay for
   themselves at each context length.
   [Metal selector dispatch](../ggml/src/ggml-metal/ggml-metal-ops.cpp#L450)

4. **Combine passes around router publication.** The
   [inter-pass profile](#metal-inter-pass-gaps-on-the-m1-pro) measured
   about 1.75 ms/token between passes within command buffers. Preserve
   the required synchronization and measure partial-hit
   ticket-to-execution time separately from the wait for expert reads.

5. **Follow up on the protected-slot sweep.** Try mode 1 separately if
   the profile points to prompt staging, measuring
   the memory effect of its conversation archive. If a few layers
   account for most exposed reads, compare per-layer cache allocations
   at the same total byte budget. If partially resident layers spend
   time launching work for resolved experts, test compacting the missing
   slots while preserving the original expert reduction order.
   [Protected slot capacity and memory](les/protected-decode-cache.md#capacity-and-memory)

Treat lower precision for pooled keys, the KV cache or selected weights
as separate experiments. Start with tensors that account for measured
traffic and check long-context retrieval and coding quality as well as
speed. The projection and PLE timings above are isolated diagnostics,
and their costs cannot be added to predict the end-to-end gain.

### Protected expert slots on the M1 Pro

On the 32 GB M1 Pro at `87fcb70`, the
[coding-agent suite](../benchmarks/README.md#coding-agent-tasks) ran three
times per setting with Qwen4-35B-A3B GSQ-RCO IQ3_XXS, live-state follow-ups,
pipeline mode 2 and zero lookahead reads. Decode rates pool all three runs.
Peak memory is the combined router and worker physical footprint reported
for the coding tasks.

| Protected slots | Tasks passed | Decode | Median suite wall time | Peak memory |
|---:|---:|---:|---:|---:|
| 60 | 15/15 | 27.97 tok/s | 215.1 s | 4.23 GB |
| 96 | 15/15 | 28.59 tok/s | 251.2 s | 6.06 GB |
| 120 | 15/15 | **29.33 tok/s** | 254.2 s | 7.12 GB |

120 slots increased decode throughput by **4.9%** over 60 slots and
used 2.89 GB more peak memory. Every run stayed below the 11 GB target
with zero swap. The 120-slot runs generated more tokens at the median
(5,540 versus 4,712), so the suite timings leave the effect on task
completion uncertain.

In a separate fixed replay, all nine runs reused the full live prefix
and generated identical tokens. Median follow-up inference time per turn,
including prefill, fell from 14.54 s at 60 slots to 13.91 s at 120 slots
(4.3%). Decode intervals fell by 1.4% over the first 32 tokens and by
7.2% over tokens 65–256. For this workload, 120 slots is the choice for
inference speed within the measured memory budget. 60 slots gives more
memory headroom.

### Recurrent projections on the M1 Pro

Against `d8303f7`, four-row Q4_K tiling on the M1 Pro and a fused
single-token recurrent output gate improved follow-up decode by **0.88%**
on a 5,551-token coding replay. The Q4_K tiling is limited to the measured
2,048 × 12,288 QKV-and-gate and 4,096 × 2,048 output projections. The gate
kernel combines RMS normalization, learned scaling and sigmoid gating.
Four-row Q6_K tiling increased isolated output-projection time from 46.13
to 51.00 µs, so the measured build kept the existing Q6_K kernel.

Both Release Metal builds used the same Qwen4-35B-A3B GSQ-RCO IQ3_XXS
weights and packed experts, a 65,536-token slot, Q8_0 KV, pipeline mode 2,
120 protected slots and zero lookahead reads. Each replay included two
tool-sized follow-ups, with 256 generated tokens per turn. The short
comparison uses the medians of three interleaved runs per build. The
43,855-token comparison is one run per build.

| Starting prompt | Follow-up decode, before → after | Follow-up inference, before → after | Peak physical footprint, before → after |
|---|---:|---:|---:|
| 5,551 tokens | 28.914 → 29.169 tok/s | 28.477 → 28.338 s | 7.241 → 7.237 GB |
| 43,855 tokens | 27.576 → 27.804 tok/s | 30.562 → 30.457 s | 8.274 → 8.267 GB |

Follow-up inference includes prefill and decode for both follow-ups.
Every reply hash and per-turn token count matched, and each follow-up
reused its live prefix. Cold prefill differed by about 0.03 s at each
length, and swap stayed at zero. The isolated kernel checks also matched
bit for bit. A single streaming pair showed median token intervals of
33.849 → 33.634 ms and p95 intervals of 36.870 → 36.667 ms.

In the baseline trace, coarse timestamps on the original compute passes
showed 28.1–28.3 ms/token in GPU passes and 4.3–4.9 ms/token between passes.
Estimated exposed demand-read wait was about 1 ms/token. Host router
polling overlapped GPU execution. Fine timestamps added pass boundaries
and substantially slowed the run. In that instrumented comparison the
fused gate reduced its stage from 0.54 to 0.14 ms/token, and the recurrent
state update stayed around 0.65 ms/token. Use the probe-free comparison for
the combined speedup and the fine trace to locate work.

### Metal inter-pass gaps on the M1 Pro

At `4c659e6`, the 32 GB M1 Pro used the recurrent projection optimization,
120 protected slots, pipeline mode 2, zero lookahead reads and GPU keepalive.
The matched 5,551-token coding replay generated 256 tokens per turn and
reused the full live prefix for both follow-ups. Timestamps sampled the
original Metal compute-pass boundaries. The counter-probed replay stayed
within the throughput range of the two Release controls, and replies
and token counts matched.

| Gap, mean ms per token | Early | Settled |
|---|---:|---:|
| Next buffer submitted and ready, awaiting GPU execution | 2.136 | 1.869 |
| Transition between passes in the same command buffer | 1.743 | 1.757 |
| Demand ticket awaiting signal after submit | 1.195 | 1.136 |
| All inter-pass gaps | **5.106** | **4.766** |

The first two intervals account for about three quarters of the gap.
Transitions into router publication account for about 1.35 ms/token
within the same-buffer interval. Exposed host encoding and commit calls
together account for at most about 0.03 ms/token. About 0.18 ms elapsed
from the final compute pass to synchronization return. The demand-ticket
interval includes reader scheduling and publication. Physical SSD
service time remains unresolved. Partial-hit layers contributed
3.21 ms/token early and 2.75 ms/token settled across all gap categories.
All-resident layers still contributed 1.79 and 2.02 ms/token. A single
43,855-token replay pair showed the same ranking.

A follow-up Metal System Trace joined the inference and keepalive queues
over 7,440 handoffs. Of the recorded post-ready interval, **81–84%**
fell after the driver submission marker and before inference executed.
All-resident handoffs had zero shared-event waits. Keepalive overlapped
**83–84%** of the post-ready interval, and inference often began while
keepalive was still executing. Instruments increased decode time by about 3.06 ms/token
relative to its adjacent control, and the system started using swap
during recording. Use the lighter trace for the absolute gap budget
and the system trace to locate the delay on the timeline.

#### GPU keepalive A/B

At `9f50cd5`, the same diagnostic Release binary ran the 5,551-token
coding replay with `env.LLAMA_GPU_KEEPALIVE` set to `1` and `0`. The four
runs used fresh workers in on, off, off, on order. Lightweight host and
command-buffer timing was enabled, with Instruments and stage counters
disabled. Replies, token counts, live-prefix reuse and sampled layer
residency all matched. System swap held at 476 MiB across all four runs.

| Post-ready gap, mean ms/token | On early | Off early | On settled | Off settled |
|---|---:|---:|---:|---:|
| All eight experts resident | 0.728 | 0.655 | 0.801 | 0.742 |
| Partial hit | 1.462 | 1.651 | 1.104 | 1.282 |
| All layers | 2.218 | 2.342 | 1.906 | 2.024 |

Disabling keepalive saved 0.06–0.07 ms/token on all-resident handoffs
and added 0.18–0.19 ms/token on partial hits. The partial-hit interval
starts after the demand signal timestamp. The full post-ready gap
grew by about 0.12 ms/token in both windows.

Pooled follow-up decode was **28.52 tok/s on and 28.44 tok/s off**.
Follow-up inference, including prefill, took 28.88 and 28.87 s
respectively. The direction of the decode difference reversed between
the two pairs. Keep keepalive enabled for this workload and prioritize
combining passes around router publication. Any further keepalive
comparison should include first-token latency after idle, long-context
decode and power.

### Short-prompt SSD overlap on the M1 Pro

With 120 protected slots, 65,536 context tokens, Q8_0 KV and zero lookahead
reads, two interleaved runs per build replayed the same 6,071-token opening
and five follow-ups with 256 generated tokens per turn. Every prompt and
reply hash matched. In the overlap build, the CPU queues the actual
router-selected reads before Metal computes the shared expert.

| Measure | `c38d60c` | Short-prompt overlap |
|---|---:|---:|
| Mean prefill for 22 new tokens, six observations | 534.7 ms | 530.8 ms |
| Mean prefill for 1,067 new tokens, four observations | 3,062.8 ms | 3,066.3 ms |
| Mean HTTP wall time across all six requests | 79.20 s | 79.00 s |
| Pooled decode | 29.18 tok/s | 29.23 tok/s |
| Peak combined router and worker footprint | 7.11 GB | 7.11 GB |

Two interleaved repeats per build with 64-token replies also preserved every
reply hash. The mean prefill times were:

| New prompt tokens | `c38d60c` | Short-prompt overlap |
|---:|---:|---:|
| 22 | 541.5 ms | 529.6 ms |
| 73 | 888.2 ms | 862.6 ms |
| 136 | 1,188.8 ms | 1,166.5 ms |
| 201 | 1,434.4 ms | 1,420.3 ms |

In a separate control with the same graph and read pool, waiting for the
reads before submitting the shared expert added 49 to 63 ms per follow-up.
The net gain against `c38d60c` was 12 to 26 ms in the short-batch replay.
Lowering the existing full-layer read threshold to 17 tokens took 1.44 s
for the 22-token follow-up versus 0.53 s in one paired diagnostic run.

System swap stayed at 476 MiB. In a separate diagnostic run, the parallel
read jobs for one 22-token append took 86 ms across the 40 layers. Mode 2
uses macOS file caching, so these timings reflect the host's warm-cache
workload.

### Research references

- **Apple Silicon GPU profiling.** Apple's MacBook Pro Metal talk
  describes how to distinguish bandwidth stalls and low occupancy.
  Its GPU timeline guide explains which counter traces to collect.
  [Metal Compute on MacBook Pro](https://developer.apple.com/videos/play/tech-talks/10580/) ·
  [Analyzing Apple GPU performance using a visual timeline](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline)
- **Quantized matrix-vector kernels.** Benazir and Lin measure how
  dequantization and cache behavior affect performance across
  quantization formats. MLX's Metal source provides a reference for
  vector loads, row tiling and SIMD reductions. Benchmark the GGUF
  shapes and formats on M1 Pro before selecting a layout.
  [Profiling Large Language Model Inference on Apple Silicon](https://arxiv.org/abs/2508.08531) ·
  [MLX Metal quantized kernels](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h)
- **Flash reads and expert residency.** Apple's work on reuse windows
  and bundling motivates measuring useful bytes and read locality.
  MoE-Infinity's activation traces and MoE-CORE's per-layer cache
  allocation suggest evaluating where another slot saves the most
  exposed I/O at a fixed capacity.
  [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) ·
  [MoE-Infinity](https://arxiv.org/abs/2401.14361) ·
  [MoE-CORE](https://arxiv.org/abs/2610.01950)
- **Sparse selection and attention.** FlashInfer shows filtered radix
  selection with explicit ties and fused index conversion. FlashMLA
  provides another example of taking selected positions directly into
  sparse attention. Both are algorithm references for the Metal
  selector and Q8_0 decode path.
  [FlashInfer fused top-k](https://docs.flashinfer.ai/generated/flashinfer.top_k_ragged_transform.html) ·
  [FlashMLA sparse decode](https://github.com/deepseek-ai/FlashMLA#deepseek-sparse-attention-dsa-decoding)
