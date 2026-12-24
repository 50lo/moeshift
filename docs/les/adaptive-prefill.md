# Adaptive prefill

Lode uses different expert-memory budgets for reading a prompt (prefill)
and generating a reply (decode). This guide describes Qwen4-35B-A3B on
Apple Silicon with Metal. Inference parallelism is fixed to one.

## Configuration

Edit the model configuration in `~/.config/lode/config.json`:

| Setting | Default | Effect |
|---|---:|---|
| `args.prefill-max-tokens` | `3072` | Maximum logical batch and physical microbatch size. Smaller batches reduce peak working memory. |
| `args.moe-prefill-bank` | `256` | Shared prefill slots. A larger bank can reduce SSD reads, using more memory. |
| `args.moe-decode-bank` | `0` | Shared expert slots retained during decode. Must be smaller than the prefill bank. Packed Qwen4 reuses the allocation for decode windows. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1` | Overlap prefill expert reads with computation. |

The three `args` entries also accept CLI overrides with the corresponding
`--` names. Runtime tuning is read from JSON, not inherited shell exports.
The preset uses window 12 and prefetch depth 3. See
[protected decode cache](protected-decode-cache.md) for slot counts.

## Execution and phase transitions

The server fills each batch with available prompt tokens up to the configured
limit. With SSD streaming, Qwen4-35B-A3B skips checkpoint splits when the
request sets `cache_prompt` to `false`. This avoids rereading experts for short
batches at the user boundary and the end of the prompt. Different batch
boundaries can change numerical rounding and the generated text, even at
temperature zero. Requests with prompt caching keep the configured checkpoints.

Packed Qwen4-35B-A3B reads full layers for batches of at least 128 tokens.
A smaller batch reads only the experts it routes to. With the ordinary layout,
full-layer reads start at 1,024 tokens. Mode 1 reads prompt batches past the
macOS file cache, so a prompt does not push out the expert pages that the next
reply reads. [Mode 2](../../configs/README.md#repeated-coding-requests-on-a-32-gb-mac)
reads through file descriptors in both phases so macOS can reuse clean pages
without mapping the expert files into the worker. Packed Qwen4-35B-A3B
alternates two layer buffers so Metal can use a layer directly while the next
one loads. With the ordinary layout, Qwen4-35B-A3B copies disjoint experts
from the staged layer into their slots concurrently.

### Qwen4 code edits

For cached text requests over 64 tokens with one checkpoint, streamed
Qwen4-35B-A3B without MTP keeps a single split 16 tokens before the end.
This leaves room for the chat suffix and edits to the final tokens. If
the latest user message starts within the preceding checkpoint spacing
(default 256 tokens), the server uses that boundary instead. It skips
the split when an existing checkpoint is already close enough.

A request that repeats the whole conversation, including the last reply, and
adds text at its end continues from the live state. It processes only the new
tokens and does not go back to a checkpoint. When those tokens fit in one
batch, streamed Qwen4-35B-A3B saves its checkpoint from the live state before
them and needs no split. If the request is then edited or its reply is
dropped, the next one repeats at most that batch and the checkpoint spacing.

The first prompt of a conversation puts its checkpoint in front of the user
message when that message is short (up to about the checkpoint spacing). The
server keeps this one in addition to the configured checkpoint, for 63 MiB.
A new conversation with the same instructions and tools starts from it and
reads only its own message. Different instructions replace it.

Continuing from the live state applies to every model with recurrent layers or
sliding-window attention, but not with a draft context (MTP). The reply then
follows from the state the model had while it generated, which rounds
differently from processing the same tokens as a batch, so its text can differ
from a run without the cache.

The server still validates the shared token prefix before restoring
recurrent state. Edits before the checkpoint may need a full prefill.
Media, MTP and multiple-checkpoint configurations retain the usual splits.
Changing the batch boundaries can change generated text through rounding.

### Qwen4-35B-A3B on Apple Silicon

On M4 Pro, large packed prefill batches (1,024 to 4,096 tokens) can split
projections between Metal and the CPU's Scalable Matrix Extension (SME).
Metal prepares half-precision operands using the same conversions as its
matrix kernel. The CPU accumulates in FP32, in the same order, and writes
disjoint output columns or complete 32-token tiles of busy experts. The
backend checks the device, vector width, storage and tensor layouts before
splitting the work. Other devices use Metal for the projections.

For Qwen4 sparse attention, the indexer selects 2,051 cells per query.
Long rows use a fixed-size histogram to find the cutoff one byte at a time.
The selection preserves the order of the original 1,024-cell runs when
resolving ties. Only membership matters when constructing the mask.
Above 65,536 cells the attention kernel continues to share keys and values
across the eight query heads of each KV head. It skips groups of eight
fully masked cells and retains the original 64-cell softmax steps.
The persistent K and V formats still come from the JSON configuration.

On the streamed Qwen4-35B-A3B Metal path, a single sequence with Q8_0 keys,
MTP off and a window up to 131,072 tokens can cache the FP32 indexer keys
after four-token pooling, RMS normalization and RoPE. With ten indexed layers
this costs 160 MiB at 128K. Each contiguous append refreshes the open block
and any new blocks. Removing a suffix trims the valid prefix. Restoring a
checkpoint or changing the slot mapping invalidates the derived keys. The
raw indexer cache remains the source for rebuilding them. Holes, permuted
slots and repeated positions use the general mapping path.

Metal can rank four-token block scores directly for batches of at least
256 tokens and for single-token decode with the indexer cache active and
at least 8,192 padded KV cells. The histogram counts all cells that share
a score and uses individual scores for mixed groups. It keeps the original
order of 1,024-cell runs when the cutoff splits a tie, including partially
visible blocks and permuted cache positions.

For the matching tiled grouped-query kernel, the selected visible cells use
one bit per cache position. This replaces the dense attention mask built from
the selection. The kernel still advances in the same 64-cell softmax steps.
Small batches and other model shapes use the existing attention path.

With the same batch size, additional context still increases the cost of
scanning scores and masks. To check for a sudden slowdown, compare adjacent
batches using the differences in token counts and elapsed times from
`prompt processing`. The logged tokens per second are cumulative.
See the [long-context check](../../benchmarks/README.md#qwen4-long-context-check).

Before switching phases, the runtime synchronizes GPU work and drains expert
readers. It invalidates cached mappings and sets the active Metal buffer ranges
for the new phase. During decode, the unused shared-bank ranges are released;
the decode windows and protected cache stay active. Virtual
addresses stay reserved while discarded host pages become reusable by macOS.
The next prefill restores the shared-bank ranges before using them.

Packed Qwen4-35B-A3B keeps most decode windows through a prompt that follows a
reply. The two layer buffers of a prompt overlap the first windows, which are
cleared as before. The windows behind them stay in the active range with their
experts, slot tables and protected scores, so the next reply starts with the
cache of the previous one. A prompt batch copies the experts that a kept
window holds and reads only the others, for single experts and for full
layers. The first prompt has nothing to keep and activates only the layer
buffers. So does a prompt from its second long batch on, which is one of at
least 1,024 tokens, or 256 in mode 2: each such batch reads every expert
file, and the file cache needs the memory more than the next reply needs the
windows. While the windows are kept, a prompt holds the decode range instead
of releasing it. The `packed streaming` diagnostic reports how many windows
can be kept: 30 of 40 with 60 protected slots, 34 with 120 and 11 with six.

Expert execution uses the common Metal phase identifiers in
`ggml/src/ggml-metal/ggml-metal-impl.h`: `ALL` (0), `RESIDENT` (1), and
`MISSING` (2). The resident/missing path requires Metal placement. Predictions
schedule reads; the actual router determines which experts are computed.

Set `env.LLAMA_MOE_QUIET` to `0` for diagnostics such as `adaptive-batch`,
`adaptive phase=prefill/decode`, `phase-scratch`, and `protected-cache`.

The pipeline stages at most 1,200 MiB of expert data per layer; larger layers
use bounded slot reads instead.

## Code and verification

The server sets batch and bank budgets in `tools/server/server-les.cpp`.
`src/llama-moe-slot.cpp` handles phase transitions and expert readers;
`src/llama-context.cpp` coordinates the graph and phase scratch memory.

With tests enabled in the build:

```sh
cmake --build build --target lode-server test-les-active-ranges test-metal-moe-phases -j 8
ctest --test-dir build -R '^(test-les-active-ranges|test-metal-moe-phases)$' --output-on-failure
```

These checks cover Metal active-range shrink/restore, the prefix bytes that
kept decode windows rely on, the Qwen4 resident skip and shared phase
constants. They are not end-to-end performance benchmarks; see the repository
README for measured inference results.
