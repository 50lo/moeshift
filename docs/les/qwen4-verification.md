# Qwen4 verification on Metal

This commit records the source used for the 42.03 tokens/s measurement.
It automatically enables the appended MTP layer for the streamed 2,048-wide
Qwen4 model with `IQ3_XXS` in the path and prefill and decode banks of
256 and 0. This experimental snapshot overrides even explicit `none`.
It was tested on text only.

The appended prediction layer proposes up to two tokens. Its vocabulary
projection covers common and recent token blocks. The target still scores
the full vocabulary and its sampler decides every emitted token. Verification
shares expert reads across up to three rows and uses temporary storage for
overflow routes. Metal records recurrent and convolution states after each
row so a rejected suffix can be discarded. The server shortens the window at
256-token boundaries to preserve the attention reduction order.

## Prototype results

On an M5 Pro, a 6,071-token prompt with 512 greedy output tokens measured
1,154 tokens/s in prefill and 42.03 tokens/s in decode. The worker peaked
at 1.81 GB. The supplied reference was approximately 1,240 tokens/s, 35
tokens/s and 1.5 GB. The prototype gained 20% in decode, below the 50%
goal. The reference was not rerun. Prefill batch size and projector setup
differed, so these are indicative comparisons.

All 512 token IDs matched the stored response. In 12 additional cases with
33 to 8,191 prompt tokens, the target FP32 logits matched saved hashes at
all 742 sampled positions, including a seeded sampling case. These checks
cover the prototype before final integration. A separate 16,383-token
check stopped when system swap use increased by about 106 MiB. That case
and memory behavior under pressure remain unverified.
