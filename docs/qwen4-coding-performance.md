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

For the next session, measure prefill and decode separately. Hold the
checkpoint policy fixed and vary one cache setting at a time. Compare
different edit positions, multi-turn tool calls and long generated patches.
Profile GPU time and waits for missing experts before changing more kernels.
Keep results within the fork.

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
