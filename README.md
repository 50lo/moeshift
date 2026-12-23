# Lode

Lode is a personal inference system for one model on one kind of machine:
Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an Apple Silicon Mac, with the model's
experts streamed from the SSD. It has two programs:

- `lode-server`, an HTTP server with an OpenAI-compatible API that handles one
  inference request at a time. It listens on localhost unless
  [configured otherwise](configs/README.md#serve-other-machines).
- `lode`, a command-line coding agent built for this server and
  this model. [Usage and limits](docs/agent.md)

It is not a general tool for running local LLMs. Lode is a fork of
[MoEShift](https://github.com/davide-troiani/moeshift), which supports more models and platforms. Other models,
backends and user interfaces from the projects it builds on have been removed.

## Results

### Qwen4-35B-A3B on a 24 GB M5 Pro

These two measurements come from upstream MoEShift, before the fork.

With the model loaded, MoEShift streamed the first token in **1.33 s** and
finished a 256-token reply in **7.10 s**, with no prompt cache or speculative
decoding.

| Input tokens | Time to first token (TTFT) | Generation | Processing | Peak worker RAM |
|---:|---:|---:|---:|---:|
| 521–523 | **1.33 s** | **36.03 tok/s** | **737 tok/s** | **3.43 GB** |

Speeds and latencies are medians of three requests.

### From launch to the first complete reply

MoEShift kept the inference worker's peak memory at **3.41 GB** through the
first reply. Both Macs had an **M5 Pro with a 20-core GPU** and the model
files on disk. Each fresh server received **522 input tokens** and generated
**256 tokens**.

| Engine |  Mac RAM | Qwen4 configuration | Peak memory | Launch to full reply |
|---|---:|---|---:|---:|
| **MoEShift** | 24 GB | GSQ-RCO IQ3_XXS | **3.41 GB**  | **13.31 s** |
| [Splash][splash] | 64 GB | MLX 4-bit + DFlash2 | 22.07 GB tracked allocations | 13.73 s |

MoEShift's median covers three launches (13.27–13.91 s). The Splash run loaded
all the weights in RAM and took 11.42 s to signal readiness and 2.31 s to
answer. [Benchmark setup](configs/README.md#qwen4-gsq-rco-iq3_xxs)

[splash]: https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-round2-m5-pro-mac-mini-bench/blob/main/results/fast_splash.json

These pre-fork figures are historical records, not current limits: the
current Lode runs the same model on 16 GB Macs, and with the 192K context
window its peak footprint can reach about 10 GB (see
[Configuration](#configuration) below).

Coding-agent and 128K-context measurements on a 16 GB M1 Mac mini are in
[the agent comparison](docs/agent.md#compared-with-pi) and
[the Qwen4 coding performance log](docs/qwen4-coding-performance.md).

## Set up a new Mac

You need an Apple Silicon Mac with at least **16 GB of RAM** and 70 GB of free
SSD space. Build from source as described in [docs/build.md](docs/build.md):

```sh
git clone https://github.com/50lo/moeshift.git
cd moeshift
```

On first launch `lode-server` opens a setup wizard. It downloads the model from
Hugging Face, prepares the expert files, writes the configuration and starts
the server. The model ID is `qwen4-35b-a3b-rco-gsq-iq3-xxs`, and the API is at
`http://127.0.0.1:8080/v1`.

Then run `lode` in a project directory. It starts the server if
none is running.

To connect from Linux, [build the agent](docs/build.md#linux-agent) and
point it at the Mac with `lode --server http://your-mac:8080`.

## Configuration

The Qwen4 preset uses a [192K-token context window](configs/README.md#192k-context-window).
The 192K test peaked at 10.52 GB on an M1 Pro, below the 11 GB process-memory
limit. Edit the JSON configuration and restart `lode-server` to use a smaller window.
[Configuration reference](configs/README.md)

See the [maintained model and verified workflows](docs/supported-architectures.md),
[architecture](docs/architecture.md) and [tool calls](docs/tool-calls.md).

## Credits and license

Lode is forked from [MoEShift](https://github.com/davide-troiani/moeshift) by Davide Troiani,
which builds on [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni),
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[ggml](https://github.com/ggml-org/ggml).

ISTA-DASLab publishes the [Qwen4 GSQ-RCO quantization](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
used by the wizard.

Original Git history and copyright notices are retained. See [LICENSE](LICENSE)
and the bundled third-party licenses. Model weights retain their own licenses.
