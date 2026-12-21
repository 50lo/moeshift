# Maintained model and verified workflows

MoEShift focuses on Qwen4-35B-A3B GSQ-RCO IQ3_XXS on Macs with Apple Silicon.
The setup wizard prepares its experts for SSD streaming, and the local HTTP
server provides chat and text completions. The GGUF architecture identifier
is `qwen4exp`. The maintained scope here is specific to this model and
quantization.

- Short and long text prompts were measured with Metal, packed SSD streaming,
  [selective weight mapping](../configs/README.md#selective-weight-mapping) and
  MTP off.
- [Cached code edits](../benchmarks/README.md#qwen4-code-edits), [128K indexer
  key reuse](qwen4-coding-performance.md#single-token-decode), and
  [repeated coding turns](qwen4-coding-performance.md#m1-pro-follow-up-measurements-and-next-experiments)
  were checked on the M1 Pro. A [128K prompt with follow-up turns](qwen4-coding-performance.md#mac-mini-m1-16-gb-128k)
  was also measured on a 16 GB M1.
- A [192K window](../configs/README.md#192k-context-window) was verified on the
  32 GB M1 Pro with a 193,590-token prompt and three cached follow-ups. The
  combined router and worker peaked at 10.52 GB, below the 11 GB limit.
- PNG input with a matching vision projector and [explicit MTP verification](les/qwen4-verification.md)
  on text were checked separately.
- The [coding agent](agent.md) was measured on five coding tasks on the
  16 GB M1. Its [tool calls](tool-calls.md) are checked against the chat
  template embedded in the GGUF.

See [setup and configuration](../configs/README.md#qwen4-gsq-rco-iq3_xxs) and
[build and test instructions](build.md). Synthetic and low-level tests check
execution and state handling. Trained-model speed and memory measurements are
recorded in the [benchmarks](../README.md#results).

The runtime loads only the `qwen4exp` architecture. Other GGUF architectures
are rejected when the model loads.
