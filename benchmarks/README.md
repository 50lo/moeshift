# Benchmarks

Measurements of the Qwen4 server and the coding agent. Reports from earlier
runs are in [results](results/). Keep results within
[50lo/moeshift](https://github.com/50lo/moeshift).

For the [Qwen4 measurements](../README.md#results), see the
[GSQ-RCO IQ3_XXS setup](../configs/README.md#qwen4-gsq-rco-iq3_xxs).

## Run the benchmark

Requires Python 3 (standard library only), an installed or built Lode, and a
working Qwen4 configuration. Open Terminal in the repository root.
Both payloads use `qwen4-35b-a3b-rco-gsq-iq3-xxs`. Update their `model`
fields if you use a different alias for the same model. Compare runs with
the same quantization and reply length. Set `args.ctx-size` to at least
`8192` to fit the long prompt and 512 output tokens.

Stop any running Lode instance and disconnect other inference clients, then:

```sh
python3 benchmarks/run.py
```

For a source build or a specific configuration:

```sh
python3 benchmarks/run.py --binary ./build/bin/lode-server --config /path/to/config.json
```

The runner uses normal Lode configuration discovery unless `--config` is
provided. It uses localhost port 8080, overriding the configured port; choose
another with `--port 8081`. Runtime tuning remains in your JSON configuration.
The runner refuses an occupied port and only stops processes it started.
Server output stays in Terminal and is not included in the report.

For each prompt, it starts a fresh server, waits for `/health`, runs one warmup
and three measured requests sequentially, then stops the server and worker.
The router loads the model lazily: the first warmup includes loading in its
wall time. Warmups are saved separately and excluded from all medians.
The runner allows 60 seconds for router startup and up to 600 seconds per HTTP
request. Failures or Ctrl-C stop the owned processes without creating a report.

Results are saved to `benchmarks/benchmark-results.json`. Existing reports are
never overwritten; use `--output benchmarks/benchmark-results-2.json` for another
session. 

## Qwen4 code edits

See the [experiment log](../docs/qwen4-coding-performance.md) for the
configuration, discarded trials and next profiling steps.

Use an existing [Qwen4 configuration](../configs/README.md#repeated-coding-requests-on-a-32-gb-mac)
and start the source build from the repository root.

```sh
./build/bin/lode-server --config "$HOME/.config/lode/config.json"
```

In another terminal run the following command. The client sends five local
Lode source files to localhost and changes only the final operand of a
C++ expression. It checks the first answer line for 41, 43 and 45, ignoring
Markdown emphasis. It never starts a server or downloads models.

```sh
python3 benchmarks/qwen4-edits.py --require-reuse
```

Use a fresh worker for the first measurement. Omit `--require-reuse` when
measuring a baseline that reprocesses the entire prompt. Add `--copies 8`
to exercise a nearly full 65,536-token context with repeated code.
Check the reported counts as tokenization and repository contents can change.

On a 32 GB M1 Pro, a Release build of this fork at `826dbcb` with the
original preset and the tuned build with the settings above produced
these results for Qwen4-35B-A3B GSQ-RCO IQ3_XXS. Each row is one request
per build, with prompt caching enabled, thinking off and temperature zero.

| Request | Original wall time | Tuned wall time | Original tokens reused | Tuned tokens reused |
|---|---:|---:|---:|---:|
| First request including worker load | 25.321 s | 25.092 s | 0 | 0 |
| Change 5 to 7 | 21.048 s | 0.967 s | 0 | 7,812 |
| Change 7 to 9 | 20.717 s | 0.960 s | 0 | 7,812 |

The edits each processed 16 of 7,828 tokens on the tuned build. These
short replies measure reuse after an edit. New prompts and long generated
answers spend more time on full prompt processing and token generation.

In a separate memory check, `--copies 8` processed 62,246 tokens and
reused 62,230 on both edits. The three answers were correct. Across
the tuned session, including 192-token generation after context growth,
the sum of the server and worker lifetime peak physical footprints was
4.80 GB (decimal, macOS `proc_pid_rusage`). Combined resident memory
sampled every 50 ms peaked at 4.73 GB. These figures exclude the system
file cache. They describe the tested workload and do not impose a hard
memory limit.

## Qwen4 long-context check

For a separate local check of the 65,536-cell boundary, use a context large
enough for the expanded prompt and reply, for example 98,304 tokens. Set
`env.LLAMA_MOE_QUIET` to `0` in the model configuration for batch diagnostics.

```sh
python3 benchmarks/qwen4-memory.py --binary ./build/bin/lode-server \
  --model qwen4-35b-a3b-rco-gsq-iq3-xxs --prompt long --prompt-copies 13
```

This repeats the user text inside one message, separated by blank lines.
With the Qwen4 template this exercises about 79k input tokens. It keeps
prompt caching off. The runner reports the reply SHA-256, token counts,
throughput and peak worker footprint. Use `--expect-sha256` for repeat
checks of the same request. With 3,072-token batches, inspect the difference
between successive elapsed times around 61,440, 64,512, 67,584 and 70,656
tokens. Exclude the shorter final batch from comparisons of equal work.
Keep this stress test separate from the fixed short and long requests.

## Qwen4 128K measurement

`qwen4-128k.py` measures cold prefill, decode and memory separately for one
request that fills a 131,072-token window. It starts the given binary with an
existing configuration, repeats the user text of [long.json](long.json) 21
times (127,051 prompt tokens with the Qwen4 template) and generates 512
tokens with prompt caching off. Stop any other Lode instance and keep the
machine quiet. The run takes about 17 minutes on a 16 GB M1.

```sh
python3 benchmarks/qwen4-128k.py --binary ./build/bin/lode-server \
  --config /path/to/config.json \
  --output benchmarks/results/qwen4-128k-<machine>-<commit>.json
```

The configuration needs `args.ctx-size` 131072 and a `timeout` that covers
the prefill. The port comes from the configuration unless `--port` is set.
The runner fails without a report unless the server processed all 127,051
tokens uncached and generated exactly 512.

The report keeps the server's `usage` and `timings`, client wall time, the
reply SHA-256, and per-process memory from macOS `proc_pid_rusage` for the
router and its worker. `sum_lifetime_peak_footprints_bytes` adds both lifetime
peak physical footprints. The two `peak_sampled_*` fields are maxima of the
combined footprint and resident size, sampled every 100 ms. It also records
the machine, installed RAM, macOS version, commit, binary SHA-256, system
swap before and after, and the model's `args` and `env` without file paths.
`dirty` reports uncommitted changes outside `benchmarks/`, `docs/` and
`tests/` at the start of the run. It describes the checkout, so rebuild
before measuring. Existing reports are never overwritten.

Server output goes to `build/bench/server.log` (`--server-log`). It can
contain private paths, so keep it out of the tracked tree. Results for this
fork are under [results](results/). For shorter contexts use `--copies N`
and optionally `--max-tokens` and `--prompt-tokens`. Only the default 21
copies check the prompt token count.

`--follow-ups N` continues the conversation on the same worker for N more
turns: a short question, a 6,000-character paste from the long prompt, and
another short question, repeated in that order. Each turn generates
`--follow-up-tokens` tokens (default 128). The report adds a `follow_ups`
list with the server timings and reply SHA-256 of each turn. This mode sends
every request with prompt caching on, because the server only keeps its
checkpoint then. The first turn then ends with a separate 16-token batch,
so compare its timings only with other `--follow-ups` runs. The runner fails
unless every later turn reused a cached prefix and generated the requested
number of tokens.

`--paste-chars` sets the length of the paste in characters. A
comma-separated list gives one value per paste, used in turn, which measures
the reading time by prompt size on one worker: `300,600,1300,2400,5200` adds
71, 128, 250, 445 and 932 prompt tokens. With `--follow-ups 30` every size
comes twice. The `prompt_n` and `prompt_ms` of each turn are in the report.

```sh
python3 benchmarks/qwen4-128k.py --binary ./build/bin/lode-server \
  --config /path/to/config.json --copies 1 --max-tokens 256 --follow-ups 5 \
  --output benchmarks/results/qwen4-turns-<machine>-<commit>.json
```

## GPU time per token

Decode rates of one build differ by about 1% between runs of a series and by
up to 6% over a day, more than most kernel changes are worth. The GPU's own
clock is steadier. Set `env.LLAMA_GPU_TIME` to `1` in the model configuration
and the worker logs one line per decode pass, which is one generated token
without MTP:

```text
[lode-server] gpu-time: rows=1 buffers=42 busy=54.151 idle=15.912 read=15.395 ms
```

`busy` is the time inside the command buffers of the pass, from Metal's
`GPUStartTime` and `GPUEndTime`. `idle` is the time between them, and `read`
is the part of it in front of a buffer that waits for an expert read. The
time between two passes (sampling and the next graph) is in neither. The
switch adds one log line per token and changes no result.

`gpu-time.py` prints the means per request of a server log, for example the
one `qwen4-128k.py --server-log` writes. `--skip N` leaves out the first N
passes of each request, while the decode windows fill.

```sh
python3 benchmarks/gpu-time.py build/bench/server.log --skip 100
```

To compare two builds, send both the same requests at temperature zero and
check that the reply hashes match, so both ran the same kernels on the same
experts. Compare `busy` for a change to a kernel and `read` for a change to
expert caching or reads. Alternate the builds (A, B, A, B) and compare medians,
because `read` depends on how much of the expert files macOS holds in its file
cache. That cache outlives the server: a server in pipeline mode 1 starts with
the expert pages the run before it left, and one in mode 2 replaces them at
its first full-layer prompt batch. On a 16 GB M1, the mean `busy` of two
requests of one build with 250 tokens each agrees within about 0.1 ms.

## Coding agent tasks

`agent-tasks.py` gives a coding agent five small Python tasks and records which
ones pass, the tokens and the time: fix a bug from a failing test (`fix-bug`),
find one in a 354-line file (`find-bug`), add a command-line flag (`add-flag`),
rename a function across files (`rename`) and write a module from a
specification (`new-module`). Any agent that reads its prompt from stdin works.
It finds the server in `LODE_URL` and the model in `LODE_MODEL`.

```sh
python3 benchmarks/agent-tasks.py --config /path/to/config.json \
  --name lode --work /tmp/agent-run \
  --output benchmarks/results/agent-tasks-<machine>-<agent>.json \
  -- "$PWD/build/bin/lode" --config /path/to/config.json --yes
```

The runner starts one server for all tasks and copies the files of each task to
`--work`, which must not exist yet. A hidden `check.py` decides whether the task
passed. The agent and the check run under macOS `sandbox-exec`: they can write
only to `--work`, connect only to the local server, and not read common
credential locations. The agent can't read the checks either. `--work` also
receives the agent and server output, which contains private paths.

Token counts and times come from the server log. `wall_s` includes the time the
agent and its tools need. Agents sample at the temperature they choose, so
repeat a run before comparing: the slowest of three Pi runs took 19% longer
than the fastest.

## Fixed requests and measurements

`run.py` sends these saved payloads:

| Payload | Prompt content | Output limit |
|---|---|---|
| [short.json](short.json) | About 50–60 tokens; everyday local inference | 512 tokens |
| [long.json](long.json) | About 6,000 tokens; synthetic workload observations | 512 tokens |

The server's `usage.prompt_tokens` records the actual input count after
applying the Qwen4 chat template.

Requests fix `temperature: 0`, `seed: 42`, `stream: false`,
`cache_prompt: false`, `max_tokens: 512` and
`chat_template_kwargs.enable_thinking: false`. Do not edit the prompts or
sampling settings for comparable reports. Each report includes the protocol
identifier (`lode-v1`) and SHA-256 of each payload. Note the repository revision with the
report so the runner version is also traceable.

512 is a maximum: a reply can end earlier. Every run preserves actual input and
output token counts and its finish reason. Compare runs with similar output
lengths. Fixed sampling does not guarantee identical output across different
runtime versions or hardware.

The report contains only allowlisted benchmark fields:

- `timings.prompt_ms` and `prompt_per_second`: server prompt-processing metrics.
- `timings.predicted_ms` and `predicted_per_second`: server generation metrics.
- `inference_ms`: sum of server prompt and generation times, excluding startup.
- `wall_ms`: client elapsed time for the complete HTTP request.
- `usage`, `finish_reason` and `timings.cache_n`: actual token counts, termination
  and prompt-cache use. Cached prompts, missing metrics and failed requests are
  rejected rather than summarized as valid results.
- Individual warmup and measured results, plus medians of the three measured
  runs. Speed medians are calculated from individual reported speeds.

No hardware, power state, swap, process list, configuration, file paths, raw
responses or generated text are collected in the report. Note hardware,
software versions, model source, configuration changes and external conditions
separately. Swap is system-wide; if you record it, distinguish before/after
readings from memory attributable to Lode.

Prompt caching is disabled, but expert caches and macOS file caches remain active.
These are warm-run measurements under your stated conditions, not cold-storage
benchmarks. Other applications can stay open; avoid other requests to Lode
while measuring so queue time does not distort the results.

## Runner checks

No model is required for the fake-server integration tests:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-benchmarks.py
```
