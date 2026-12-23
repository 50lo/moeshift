# Working on Lode

Use [50lo/moeshift](https://github.com/50lo/moeshift) for all.
Don't create PRs. You can commit directly to `main` branch, or create
temporary branches for unfinised work and merge them to main when work is done.
Share benchmark results only within the fork.

## What this project is

Lode is one personal system, not a generic way to run local LLMs:

- `lode-server`, an HTTP server that serves Qwen4-35B-A3B GSQ-RCO
  IQ3_XXS on macOS with Apple Silicon and streams its experts from the SSD.
- `lode`, a coding agent written for that server and that model.

Everything else from the projects it was forked from (llama.cpp,
llama.cpp-omni, ggml) has been removed, except code that the Qwen4 runtime or
the agent still runs through. Shared files such as `src/llama-arch.cpp`,
`src/llama-vocab.cpp`, `common/arg.cpp` and the vision encoders in
`tools/mtmd` still mention other models because untangling them was not worth
the risk. When you work in that code and a branch is clearly unreachable for
Qwen4, removing it is welcome.

## Rules

- Do not add other models, backends, user interfaces (web or terminal),
  alternate application modes, speculative decoding or upstream tools and
  examples. The build has the Metal, CPU and Accelerate (BLAS) backends only.
- Keep documentation and tests focused on Qwen4 and the agent. Keep
  docs/supported-architectures.md accurate about the maintained model and
  tested behavior.
- The application starts an HTTP server that listens on localhost by default.
  Setting `host` to `0.0.0.0` or `::` in the JSON configuration lets other
  machines on a trusted network use it. Inference parallelism is always one.
- Runtime tuning belongs in the JSON configuration. Document supported options
  and their practical effects; avoid adding another tuning mechanism.
- Prefer small changes, removal of redundancy and reuse of existing components.
  Ask before adding dependencies. Preserve validation and error handling.
- Match existing code style. Verify affected behavior with focused checks and
  state what was not tested. Do not claim benchmark improvements without data.
- Do not commit models, expert files, binaries, credentials or machine-specific
  configuration. Preserve licenses and copyright notices.
- Commit or push only when explicitly authorized. Use separate focused commits
  with concise English subjects. Do not rewrite history or change repository
  visibility without explicit permission.
- Include documentation and required assets with the corresponding changes.

## Build and test

See [building from source](docs/build.md). All native tests run through CTest
and need no model; the Python checks are listed in the same document. For
runtime changes, also test with the real model when possible, and say which
checks you ran and which need hardware or files you do not have.

## Running from source with a local model

Always launch the source build from the checkout with the existing config so
Lode skips the setup wizard and reuses the downloaded GGUFs and prepared experts.

```sh
./build/bin/lode-server --config "$HOME/.config/lode/config.json"
```

See [configuration](configs/README.md), the [agent](docs/agent.md) and the
runtime documents under [docs/les](docs/les/).
