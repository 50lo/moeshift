# Qwen4 verification on Metal

The Qwen4-35B-A3B GSQ-RCO IQ3_XXS SSD preset selects two MTP proposals
automatically for text. The worker checks the GGUF metadata, including the
appended prediction layer. No additional model file is required. Automatic
selection uses prefill and decode banks of 256 and 0, the prefill pipeline,
a 12-slot decode window, lookahead with depth 3 and six protected slots.

Use `"spec-type": "none"` in the model's `args` to disable MTP or
`"spec-type": "draft-mtp"` to request it explicitly. Look for
`Qwen4 IQ3_XXS draft-mtp n_max=2` at worker startup. Requests containing
media use ordinary target decode. The draft context still takes memory.

The appended prediction layer proposes up to two tokens. Its vocabulary
projection covers common and recent token blocks. The target still scores
the full vocabulary and its sampler decides every emitted token. Verification
shares expert reads across up to three rows and uses temporary storage for
overflow routes. Metal records recurrent and convolution states after each
row so a rejected suffix can be discarded. The server shortens the window at
256-token boundaries to preserve the attention reduction order.

## Prototype results

Commit `5f78910` preserves the measured runtime sources. That snapshot
selected MTP by filename even when explicitly disabled. The subsequent
commit checks metadata, honors `none` and keeps media off the draft path.
The numbers below apply to the snapshot.

On an M5 Pro, a 6,071-token prompt with 512 greedy output tokens measured
1,154 tokens/s in prefill and 42.03 tokens/s in decode. The worker peaked
at 1.81 GB. The worker accepted 295 of 431 draft tokens. The run used
`benchmarks/long.json` with the Qwen4 alias, ten threads, a 3,072-token
prefill limit, Q8_0 keys and values and the mapped BF16 projector. No
swap growth was observed during this run. The supplied reference was approximately 1,240 tokens/s, 35
tokens/s and 1.5 GB. The prototype gained 20% in decode, below the 50%
goal. The reference was not rerun. Prefill batch size and projector setup
differed, so these are indicative comparisons.

All 512 token IDs matched the stored response. In 12 additional cases with
33 to 8,191 prompt tokens, the target FP32 logits matched saved hashes at
all 742 sampled positions, including a seeded sampling case. These checks
cover the prototype before final integration. A separate 16,383-token
check stopped when system swap use increased by about 106 MiB. That case
and memory behavior under pressure remain unverified.
