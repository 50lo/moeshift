# Coding agent

`lode` is a small command-line coding agent for the Lode server.
It works on the files in the current directory. It is a separate program, so
the server itself keeps its single mode.

```sh
cmake --build build --target lode-server lode -j 8
cd /path/to/project
/path/to/checkout/build/bin/lode
```

On macOS, it reads the same configuration as `lode-server` (`--config` selects another
file) and uses its single Qwen4 model profile. It connects to
the server on the configured port. If none is running, it starts the `lode-server`
next to it and stops that server when it exits.

## A server on another machine

The [Linux agent build](build.md#linux-agent) connects to a running server on
a Mac.

`--server` points the agent at a `lode-server` that already runs elsewhere, so
the engine can have a Mac to itself. The agent still works on the files of the
machine it runs on. It never starts or stops this server.

```sh
lode --server my-home-computer.local
```

| Value | Connects to |
|---|---|
| `my-home-computer.local` or `192.168.1.218` | `http://` on the port of the local configuration, or 8080 without one |
| `my-home-computer.local:8080` | `http://` on that port |
| `http://my-home-computer.local:8080` | That URL. Without a port it is 80 |
| `https://lode.example` | That URL through TLS, port 443 unless given. A trailing `/v1` is accepted |

The server has to [listen on the network](../configs/README.md#serve-other-machines).
`lode-server` itself speaks plain HTTP, so an `https://` address needs a
reverse proxy in front of it, with a certificate that the agent's system trusts.

The machine with the agent needs no configuration. The agent gets the single
model ID from the running server and uses a 196,608-token conversation limit.
It uses the local configuration's `timeout` if present. With no configuration,
the timeout is 2,400 seconds. The agent connects directly to the server.

| Input | Effect |
|---|---|
| A line of text | Work on it until the model stops calling tools. End a line with `\` to continue on the next one. |
| `/new` | Start a new conversation. |
| `/quit` or Ctrl-D | Leave. |
| Ctrl-C | Stop the current reply or command. |

With a prompt as an argument or on stdin the agent runs once and exits with
status 0 when the model finished. The reply goes to stdout, everything else to
stderr. `--no-thinking` skips the thinking before each reply.

## Tools and permissions

The model has `read`, `search`, `edit`, `write` and `bash`. `edit` and `write`
only change files in the working directory. `bash` asks before each command and
can do anything your account can. Use `--yolo` in a sandbox to run commands
without confirmation. `--yes` is an alias. Without a terminal, Bash commands
require one of these flags. The sandbox itself is provided by the caller.

Use `read` with a one-based `offset` and a line-count `limit` to read a
section of a text file. Both are optional. The defaults are line 1 and 200
lines, subject to the output size limit.

An `AGENTS.md` in the working directory is added to the instructions. It is
processed at the start of every conversation, so keep it short.

## Rules that follow from the engine

- **The conversation only grows at its end.** Qwen4 has recurrent layers, so
  the server can't rewind a conversation to an arbitrary point. Messages,
  thinking and tool calls go back exactly as the model wrote them. There is no
  automatic summary of old messages.
- **New text is expensive.** Tool output is limited to 8,000 bytes and `read`
  to 200 lines per call. Generated text costs the most, so the tools favour
  small edits over complete files.
- **Replies are limited** to 4,096 tokens, 1,024 of them for thinking. The
  server rejects a conversation with a cut-off tool call. The agent leaves such
  a call out and asks the model to continue in smaller steps.
- **A conversation stops at 196,608 tokens**, or at the configured `ctx-size`
  if that is smaller.

The limits are constants at the top of
[agent.cpp](../tools/agent/agent.cpp) and
[agent-tools.cpp](../tools/agent/agent-tools.cpp).

## Compared with Pi

The [five tasks](../benchmarks/README.md#coding-agent-tasks) on a 16 GB M1 Mac
mini with Qwen4-35B-A3B IQ3_XXS, pipeline mode 2 and 60 protected slots. Pi 1.5.0
ran with its default tools and prompt, thinking on, and no extensions or skills.
Each row is the mean of three runs of all five tasks, with the range of the total
time. The first two rows used the same server binary. The last one has the change
that lets a follow-up
[continue from the live state](qwen4-coding-performance.md#continue-from-the-live-state):

| Agent | Passed | Total time | Reading | Writing | Tokens read | Tokens written |
|---|---:|---:|---:|---:|---:|---:|
| Pi 1.5.0 | 15 of 15 | 738 s (668 to 795) | 199 s | 535 s | 23,518 | 7,053 |
| `lode` | 15 of 15 | 539 s (527 to 549) | 151 s | 384 s | 15,283 | 5,055 |
| `lode`, live state | 15 of 15 | 504 s (472 to 542) | 135 s | 365 s | 12,114 | 4,788 |

In the first two rows, writing the module takes the largest share of the
difference: 230 s against 381 s. On the other four tasks together the agent
needed 13% less time. The live state saves reading time. Its effect on the total
is within the variation between runs, and Pi was not measured with it. Five small
Python tasks say little about larger projects or other languages.

## Checks

The focused test uses a scripted server and needs no model:

```sh
python3 tests/test-lode-agent.py build/bin/lode
```

[benchmarks/agent-tasks.py](../benchmarks/agent-tasks.py) runs five small coding
tasks with a real model and records which ones pass, the tokens and the time. It
takes any agent command, which allows a comparison with other agents:

```sh
python3 benchmarks/agent-tasks.py --config /path/to/config.json \
  --name lode --work /tmp/agent-run --output /tmp/agent-run.json \
  -- "$PWD/build/bin/lode" --config /path/to/config.json --yolo
```

Each task is a directory in `benchmarks/agent-tasks` with the prompt, the
files and a hidden check. The runner limits the agent with `sandbox-exec`: it can
write only to the `--work` directory, connect only to the local server and not
read common credential locations.
