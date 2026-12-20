# Protected decode cache

Qwen4-35B-A3B uses a two-tier, demand-scored LRFU decode cache.
Configure it inside the model configuration's `env` object in
`~/.config/moeshift/config.json`:

```json
{
  "LLAMA_MOE_DECODE_WINDOW": 12,
  "LLAMA_MOE_LOOKAHEAD_PREFETCH": 1,
  "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": 3,
  "LLAMA_MOE_PROTECTED_SLOTS": 6
}
```

These are model configuration entries, not shell exports. The router isolates workers from
inherited tuning variables. Positive protected slots require window 12,
prefetch enabled and depth 3. Set protected slots to `0` to disable the
protected tier. The CLI override is `--moe-protected-slots N`.

## Slot ownership

Each layer budgets **15 base slots** (12 decode + 3 prefetch). The
Qwen4 preset adds **6 extra slots**. Recent and protected are logical groups.
Promotion
and demotion change metadata without moving expert weights or tensor addresses.

With a positive protected budget, packed Qwen4-35B-A3B IQ3_XXS reserves 11
recent slots for eight routed experts and up to three pending reads. The
remaining slots are protected. The six-slot setting therefore gives 11 recent
and 10 protected slots, still 21 in total. After 16 demand updates, prefetch
skips candidates with a score below 0.35 once it has submitted one read for
the next layer. The router still selects all eight experts independently.

- A recent hit updates recency.
- A protected hit promotes the expert to recent, demoting the oldest eligible
  recent expert when necessary.
- A miss uses a free recent slot if possible. Otherwise it selects an eligible
  recent victim and considers demoting it into the protected group.
- With no free physical slot, protected admission compares that recent expert's
  score with the lowest-scoring eligible protected expert. The recent expert is
  retained if its score is at least as high; otherwise the recent slot is reused.
- Protected score ties use age. Victim selection excludes requested experts and
  pending reads, and prefers avoiding predicted experts.

Prefetch uses the same slot policy. Pending reads pin their slots until
publication. Phase changes synchronize readers and GPU work before invalidating
mappings and score history. Packed Qwen4-35B-A3B
[keeps most windows](adaptive-prefill.md#qwen4-35b-a3b-on-apple-silicon) and
their scores through a prompt that follows a reply.

During [Qwen4-35B-A3B decode](../architecture.md#residentmissing-overlap),
lookahead ranks eight candidates for the next layer and skips cached experts
before applying the read limit. This can increase SSD traffic without adding
slots or changing the router's selection.

On packed Qwen4-35B-A3B, setting `LLAMA_MOE_PREFETCH_READ` to `0` skips the
lookahead projection and loads experts on demand. Keep lookahead enabled
with depth 3 to preserve the window layout. All 15 base slots remain available.
This trades advance reads for less GPU work and can help with a large protected
cache. A smaller cache or a cold SSD may benefit from the default two reads.

## Demand LRFU scoring

Before slot assignment, each layer updates one score per expert:

```text
score[expert] = 2^(-1/32) * score[expert] + is_requested[expert]
```

Every expert selected by the actual router receives one vote, whether hit or
miss. Prefetch alone adds no votes. The fixed half-life is 32 updates. A vote retains 1/16 of its weight after 128 updates.
This adapts the recency-weighted
frequency idea from [LRFU](https://www.openu.ac.il/home/wiseman/2os/lru/lrfu.pdf)
to protected admission and eviction. It does not change expert selection,
weights or precision. The half-life is not a measured optimum for every workload.

## Capacity and memory

The protected-slot limit is `min(prefill bank, expert count, 1024) - 15`.
With the Qwen4 prefill bank, valid values are 0–241. Invalid capacities are rejected.

| Tested quantization | Expert layers | Extra memory per protected slot across layers |
|---|---:|---:|
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS | 40 | 47.3006 MB |
| Qwen4-35B-A3B UD-Q4_K_M | 40 | 78.7087 MB |

These are expert tensor bytes (decimal).

Set `env.LLAMA_MOE_QUIET` to `0` to see `protected-cache` diagnostics.

## Code and verification

- Policy: `src/llama-moe-protected-cache.h`.
- Demand, prefetch and phase integration: `src/llama-moe-slot.cpp`.
- Policy checks: `tests/test-les-protected-cache.cpp`.

```sh
cmake --build build --target test-les-protected-cache -j 8
ctest --test-dir build -R '^test-les-protected-cache$' --output-on-failure
```
