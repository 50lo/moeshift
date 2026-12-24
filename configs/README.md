# Lode configuration

Select Qwen4-35B-A3B GSQ-RCO IQ3_XXS in the wizard to prepare its
SSD-streamed expert files. Its model ID and alias are
`qwen4-35b-a3b-rco-gsq-iq3-xxs`. The wizard starts with 256 prefill slots
and 6 extra protected slots per decode layer. See the
[verified model behavior](../docs/supported-architectures.md).

## Manual setup

1. Download the [Qwen4 IQ3_XXS first shard][qwen4-model] and
   [BF16 n-gram table][qwen4-ngram]. If you already prepared experts for
   that exact GGUF, skip to step 3.

   Name the BF16 table `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`
   and put it next to shard 1. The setup wizard handles this naming when it
   downloads the files or uses a local copy.

2. Prepare and verify the experts from the source checkout, with the Python
   environment from the [build instructions](../docs/build.md). The example
   assumes the GGUF shards are in Downloads. `MODEL` names the first shard;
   `EXPERTS` must be a new or empty directory. Keep both the GGUF and the
   prepared files.

   ```sh
   MODEL="$HOME/Downloads/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
   EXPERTS="$HOME/.lode/models/qwen4-35b-a3b-rco-gsq-iq3-xxs/experts"
   .venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
   .venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
   ```

3. Open the configuration file printed by the wizard. For the default or XDG location:

   ```sh
   open -e "${XDG_CONFIG_HOME:-$HOME/.config}/lode/config.json"
   ```

   Under `models`, find `qwen4-35b-a3b-rco-gsq-iq3-xxs`. In its `args`,
   replace `model` with the full GGUF path and `moe-experts` with the full path
   to the folder containing `manifest.json`. Use actual paths in JSON:
   `~` and `$HOME` are shell shortcuts and are not expanded there.
   Keep the existing alias and tuning values.

4. Save the file and run `lode-server` or `lode`. The first inference
   request loads the model.

[qwen4-model]: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true
[qwen4-ngram]: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf?download=true

## Qwen4 GSQ-RCO IQ3_XXS

Select Qwen4-35B-A3B GSQ-RCO IQ3_XXS in the wizard or follow the
[manual setup](#manual-setup). Allow 70 GB on the SSD for both GGUF files and
the extracted experts.

The [Qwen4 benchmarks](../README.md#results) used this model with
`args.threads` set to `10`, `env.LLAMA_MOE_PROTECTED_SLOTS` set to `14` and
`env.LLAMA_MOE_QUIET` set to `0` for diagnostics.

For faster decode with a larger expert cache, change these two entries in
the Qwen4 model's existing `env` object.

```json
{
  "LLAMA_MOE_PROTECTED_SLOTS": 36,
  "LLAMA_MOE_PREFETCH_READ": 0
}
```

Keep the 12-slot window, lookahead enabled with depth 3, 256 prefill slots,
zero shared decode slots and `args.spec-type` set to `none`. The 30 extra
slots over the six-slot preset add about 1.42 GB of expert storage. The
packed path skips prediction work and reads missing experts on demand.

### 192K context window

The Qwen4 preset uses `args.ctx-size: 196608` (192K tokens), the largest
verified window. This budget includes the prompt, conversation history and
generated reply. Reduce `args.ctx-size` to lower memory use on smaller Macs.
The bundled preset allows 2,400 seconds of HTTP inactivity for long prefills.

On the 32 GB M1 Pro, Release Metal revision `8e6e571` processed a fresh
193,590-token prompt and three cached follow-ups without truncation. The
combined router and worker footprint peaked at **10.52 GB (9.80 GiB)**,
479 MB below the 11 GB process-memory limit. System swap use was unchanged
before and after. The measured profile used Q8_0 KV, one checkpoint,
3,072-token prefill batches, pipeline mode 2, 120 protected slots, zero
lookahead reads and MTP disabled. The measurement covers that profile on
that machine.

### Repeated coding requests on a 32 GB Mac

For the packed Qwen4-35B-A3B IQ3_XXS preset, change these three fields in
the existing model's `env` object. Keep the GGUF and expert paths, the
configured context window and one checkpoint. Restart the server after editing.

```json
{
  "LLAMA_MOE_PREFILL_PIPELINE": 2,
  "LLAMA_MOE_PROTECTED_SLOTS": 60,
  "LLAMA_MOE_PREFETCH_READ": 0
}
```

Mode 2 lets macOS cache expert reads across prompts, including the
full-layer reads of prompt batches. It keeps the active conversation and skips
the separate archive of previous conversations, which otherwise has an
8 GiB budget. Returning to an unrelated conversation may require processing
its prompt again. macOS can use spare RAM for reclaimable file pages beyond
the app's own footprint. The 60 protected slots add about 2.55 GB of expert
storage over the six-slot preset. A prompt that follows a reply
[keeps most of it](../docs/les/adaptive-prefill.md#qwen4-35b-a3b-on-apple-silicon)
in memory, so the next reply starts with the experts of the previous one.
For lower memory use, restore the three values to `1`, `6` and `2`,
respectively.

Keep `cache_prompt` enabled in your client and put stable context before
frequently edited text. See the [edit benchmark](../benchmarks/README.md#qwen4-code-edits)
and [checkpoint policy](../docs/les/adaptive-prefill.md#qwen4-code-edits).

### Coding requests on a 16 GB Mac

Keep `LLAMA_MOE_PREFILL_PIPELINE` at `1`, the preset's value. Mode 1 reads
prompts past the macOS file cache. On 16 GB that cache cannot hold the
12.6 GB of expert files, and a prompt read through it pushes out the expert
pages which the next reply needs. For faster replies change these two fields
in the model's `env` object and restart the server:

```json
{
  "LLAMA_MOE_PROTECTED_SLOTS": 60,
  "LLAMA_MOE_PREFETCH_READ": 0
}
```

Measured on a 16 GB M1 Mac mini with a 131,072-token window, on a
6,071-token conversation with twelve follow-ups of 22 to 957 tokens:

| Protected slots | Lookahead reads | Decode | Peak physical footprint |
|---:|---:|---:|---:|
| 6 (preset) | 2 (preset) | 14.63 and 14.68 tok/s | 1.89 GB |
| 6 | 0 | 15.10 and 15.33 tok/s | 1.89 GB |
| 60 | 0 | 15.56 tok/s | 4.45 GB |
| 120 | 0 | 15.96 tok/s | 7.24 GB |

Mode 2 with 60 slots gave 13.78 to 15.00 tok/s on the same conversation and
took 7% longer to read its prompts. In coding-agent tasks the two modes
decoded alike and mode 1 read requests of 256 to 1,023 tokens 7% faster. See
the [measurements](../docs/qwen4-coding-performance.md#reading-time-by-prompt-size-on-the-base-m1).

## Images with Qwen4

Download [the Qwen4-35B-A3B BF16 vision projector](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf).
Add `"mmproj": "/path/to/mmproj-Qwen4-35B-A3B-BF16.gguf"` to `args` for your existing
Qwen4-35B-A3B model. Keep the existing model ID, GGUF shards and expert
directory. Relative projector paths resolve from the configuration file.
Lode loads the projector with the model on the first request. The
projector and its working buffers require additional memory.

On `POST /v1/chat/completions`, send an array of `text` and `image_url`
parts in the user message. Put the image bytes in a base64 data URL. The
server accepts inline images, so the client reads local files or fetches
remote images before sending them. This example sends a PNG:

```sh
python3 - image.png qwen4-35b-a3b-rco-gsq-iq3-xxs <<'PYTHON' | \
  curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path
import sys

image = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
print(json.dumps({
    "model": sys.argv[2],
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
    ]}],
    "max_tokens": 128,
}))
PYTHON
```

Use the alias and port from your configuration. Text-only chat still works
with the same alias. Set `"stream": true` in the request for SSE output.

## Configuration reference

Lookup order: explicit `--config FILE`, `lode.json` in the current directory,
`$XDG_CONFIG_HOME/lode/config.json`
(or `~/.config/lode/config.json`). When none exists, an interactive launch opens the setup wizard.
Model file paths resolve relative to the configuration file.

Command-line settings apply to every configured model. The JSON configuration is the
single source of runtime tuning: shell variables starting with `LLAMA_`, `GGML_`,
`LES_` and `MB_` are not inherited by inference workers. The server listens on
localhost unless [`host` says otherwise](#serve-other-machines) and handles one
inference request at a time.

The bundled Qwen4 profile sets `"timeout": 2400` at the JSON root to allow
up to 40 minutes of HTTP read/write inactivity. `--timeout` overrides this value. This is not a total
inference deadline. With `"stream": false` (the default), prompt processing and
generation must finish within the read timeout because the worker waits for the
complete result before responding. With `"stream": true`, the timeout applies
before the first SSE chunk (including prompt processing) and during later pauses
without data. A stream that keeps sending data can run longer than the timeout. Clients may have shorter timeouts
of their own. The separate model-loading deadline remains 600 seconds.

The SSD presets use a 12-slot decode window and prediction depth 3.
Positive protected slots require that combination with prefetch enabled.
The policy scores actual router demand with a 32-step half-life.

| Setting | Default and purpose |
|---|---|
| `host`, `port` | `127.0.0.1`, `8080`. `host` is a localhost address, or `0.0.0.0` (IPv4) or `::` to [listen on all interfaces](#serve-other-machines) |
| `fan_boost` | `false`. Enables the [experimental fan boost](#experimental-fan-boost) on the MacBookPro18,1 or Macmini9,1 when the local helper is running. |
| `timeout` | `2400` seconds in the bundled Qwen4 config, `600` when omitted; HTTP read/write timeout for the public server, proxy and worker. Integer in `1..2147483`. Increase it for slow prompt processing or long non-streaming responses. |
| `args.model`, `args.moe-experts` | First GGUF shard (required); matching expert directory/manifest for SSD profiles |
| `args.mmproj` | Optional path to the matching GGUF vision projector for image input in chat |
| `args.spec-type` | Defaults to `none`. Only an explicit `draft-mtp` enables [MTP verification](../docs/les/qwen4-verification.md) on Qwen4 with an appended prediction block. This requires extra worker memory. |
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `196608` tokens for Qwen4; `1` checkpoint |
| `args.threads` | `8` CPU threads |
| `args.prefill-max-tokens` | `3072` tokens per prefill microbatch |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `256` prefill slots, `0` shared slots during decode. Larger prefill banks use more RAM. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` KV quantization; the Qwen4Exp indexer stores keys only |
| `args.no-mmap` | `false` for Qwen4 to enable [selective weight mapping](#selective-weight-mapping) on Apple Silicon; `true` to disable mapping. |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `6` extra slots. [Packed Qwen4](../docs/les/protected-decode-cache.md#slot-ownership) also assigns four base slots to the protected tier when enabled. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Reserve `3` prefetch slots and read at most `2` experts. [Qwen4-35B-A3B](../docs/les/protected-decode-cache.md#slot-ownership) ranks eight candidates and skips cache hits. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `0` disables pipelining, `1` overlaps prefill reads with computation (default), `2` enables [cached reads for packed Qwen4](#repeated-coding-requests-on-a-32-gb-mac). |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |
| `env.LLAMA_GPU_TIME` | Unset or `0`: off. `1` logs the [GPU time of every decode pass](../benchmarks/README.md#gpu-time-per-token) for comparing builds. It changes no result. |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

The installed template is `share/lode/lode.json`. Guided setup fills in the model and expert paths. Manual setup copies the template unchanged and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.lode/models/<model-id>/`; local GGUFs stay in place.

Existing configurations are not updated automatically; set `"no-mmap": false` in an existing Qwen4 configuration to enable selective weight mapping.

An invalid user configuration can be reconfigured interactively. Lode reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.

## Experimental fan boost

This source-build prototype supports `MacBookPro18,1` (M1 Pro, two fans) and
`Macmini9,1` (M1, one fan) with direct AppleSMC fan control. From the
checkout, build the helper and install it as a launchd service from the macOS
account that runs `lode-server`:

```sh
cmake --build build --target lode-fan-helper
./scripts/lode-fan-helper.sh install
./scripts/lode-fan-helper.sh status
```

Installation and removal prompt for administrator privileges. Set
`"fan_boost": true` at the top level of the server JSON to opt in, then run
`lode-server` as your normal user. The helper accepts requests over a local
socket owned by that user. The worker starts requesting a boost after
two seconds of active inference. The helper starts every fan at 2,500 RPM and
reasserts that target up to three times, about a second apart, while inference
stays active. It steps up to 3,200 RPM if the hottest sampled CPU/GPU
temperature stays at or above 75 °C for five seconds during inference. When inference goes idle, the
helper holds the current speed for 30 seconds. Resumed inference cancels the
idle timer. A boost has no time limit: it lasts while inference keeps sending
heartbeats, so a long prompt stays cooled to the end. The helper yields to
macOS on a lost worker connection, no heartbeat for 60 seconds during
inference (the worker sends one per batch), missing readings, a sampled
CPU/GPU sensor at 85 °C, or serious system thermal pressure. It also yields
if a fan fails to spin up within the allotted window; the initial 2,500 RPM
target gets up to 20 seconds. Before the Mac sleeps, the helper ends the boost
and verifies automatic mode, and it starts no boost until the Mac wakes. Lode
continues serving requests if it cannot connect to the helper.

While a boost holds the fans, macOS cannot raise them. A boost holds a fixed
2,500 or 3,200 RPM, and as the chip heats up macOS could ask for more: an
M1 Pro reached 4,306 and 4,767 RPM in automatic mode. The 85 °C handoff is
what bounds that. A watchdog thread checks that the helper's loop keeps
running. If an SMC or HID call blocks it for 10 seconds, the watchdog restores
and verifies automatic mode on every fan through its own SMC connection and
exits the helper. launchd restarts it, and it verifies automatic mode again.
A helper that hangs while starting exits the same way, so launchd tries
again.

The Mac mini's SMC has no GPU die temperature keys, and its CPU keys read up
to 5 °C below the PMU die sensors under GPU load. On that model the helper
also reads the 15 PMU die sensors through IOHIDEventSystem and uses the
hottest of both sets. A missing sensor, one below 10 °C, or one whose value
has not changed for 30 seconds during a boost counts as a missing reading.
Every sensor of the Mac mini changed at least every 6 seconds, at idle and
under GPU load. `status` prints each fan and the hottest reading. In one
128K run on the 16 GB Mac mini, the boost held 2,500 RPM for all 13 minutes
and lowered the hottest reading from 72.4 to 65.6 °C at peak and from 64.7 to
59.8 °C on average. Prefill and decode speed did not change: macOS kept the
fan at about 1,700 RPM and did not slow the chip at 72 °C.

The helper records each fan it is about to change in a root-only file under
`/var/run`. After a crash, launchd restarts the helper. It replaces its stale
socket and restores and verifies automatic mode for each recorded fan before
accepting a new request. The helper waits for new requests while the server is
idle, with the fans under macOS control after the idle hold.

Run `./scripts/lode-fan-helper.sh uninstall` to stop the job, recover any
pending fan overrides, and verify every fan is in automatic mode before
removing the installed files. For a different helper build, uninstall first
and then install the new build. The helper logs to
`/var/log/dev.50lo.lode-fan-helper.log`. Close other manual fan controllers
during the prototype.

To try the helper in the foreground, use
`sudo ./build/bin/lode-fan-helper "$(id -u)"` with the launchd service uninstalled.
Ctrl-C restores automatic mode and removes the socket. A foreground helper
also exits after four minutes without a client.

## Serve other machines

By default only programs on the same Mac reach the server. To run the engine on
one Mac and the [agent](../docs/agent.md#a-server-on-another-machine) on
another, set `host` at the root of the configuration to `0.0.0.0`, or to `::`
for IPv6, and restart `lode-server`. `--host 0.0.0.0` does the same for one
launch. Other addresses are rejected.

```json
{
  "host": "0.0.0.0",
  "port": 8080
}
```

The server has no authentication and no encryption: every machine that can
reach the port can run inference and read replies. Use this only on a network
you trust, and allow incoming connections for `lode-server` if the macOS
firewall asks. For HTTPS put a reverse proxy in front of the server and leave
`host` on localhost. The worker process always stays on localhost. With
`0.0.0.0` or `::` an agent on the same Mac still works without `--server`.

## Selective weight mapping

With `"no-mmap": false` the worker maps the token embedding, output weights and
compatible Metal vision projector read-only from the GGUF files.
On Qwen4-35B-A3B, Metal can release the mapped projector until the first
image arrives. For streamed Qwen4-35B-A3B the mapping also includes other eligible CPU and Metal
weights of at least 256 KiB. The worker avoids copying those tensors into
private memory. macOS can reclaim clean file-backed pages and read them
again as needed. The expert slots and KV cache still use runtime buffers.
Set `"no-mmap": true` to disable selective mapping.
