# Build MoEShift from source

Requires Apple Silicon, Apple Command Line Tools and CMake. Python 3.10+ is
needed for the setup wizard, expert preparation and the Python checks. The
Python dependencies are those of the bundled GGUF package; see
`gguf-py/pyproject.toml`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j 8
cmake --install build --component moeshift
```

The build contains `moeshift`, `moeshift-agent` and the tests. The install
step copies the server, the [coding agent](agent.md), the default
configuration and the setup and expert preparation scripts. The setup wizard
runs with `python3` from `PATH`, so activate a Python environment with the
GGUF dependencies before the first run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ./gguf-py
source .venv/bin/activate
~/.local/bin/moeshift
```

The first run sets up Qwen4 and starts the server. Later launches use the
saved configuration directly. To prepare experts by hand from the checkout:

```sh
.venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
.venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
```

`MODEL` must name the first GGUF shard and `EXPERTS` a new output directory.
Keep the original shards alongside the generated files.

## Checks

None of these needs the model. The native tests cover the Qwen4 Metal
kernels, SSD expert streaming, the expert caches, context growth and state,
and the chat template and tool-call parsing that the agent relies on
(see [tool calls](tool-calls.md#checks)). The Metal tests use the GPU.

```sh
ctest --test-dir build --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-router.py build/bin/moeshift
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-agent.py build/bin/moeshift-agent
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-benchmarks.py
.venv/bin/python tests/test-moeshift-onboarding.py
.venv/bin/python tests/test-moeshift-inference.py build/bin
```

Run `test-benchmarks.py` in the foreground: started in the background, the
shell makes it ignore SIGINT and its interrupt test fails.

The inference check needs `numpy` and `pyyaml`. It creates a temporary
synthetic Qwen4 GGUF with full and recurrent attention layers and generated
weights, then checks chat, completions and live follow-up reuse with CPU and
GPU offload.

`tests/test-kv-state-compat.hex` contains one baseline M-RoPE cell (position 5,
spatial x=7/y=11, sequence 0) and F32 K/V rows. It was accepted and reproduced
byte-for-byte by upstream `96bbf61`; the regression test restores it with the
Qwen4Exp extended layout for the whole context and for a single sequence.

The parent-lifetime check needs the real model. It takes the executable and a
model configuration:

```sh
python3 tests/test-moeshift-parent.py build/bin/moeshift "$HOME/.config/moeshift/config.json"
```

## Application version and release checks

`moeshift --version` prints the application version from `moeshift-version.txt`.
This filename deliberately avoids shadowing the C++ `<version>` header on macOS.
Source archives use that version directly. Git checkouts whose HEAD is not exactly
`v<version>` or have tracked modifications append `-dev` and skip update checks.
Reconfigure CMake after changing tags or checkout state. Existing upstream build
numbers remain independent of the MoEShift application version.

For a release, update `moeshift-version.txt`, commit it with the release changes,
create the matching `v<version>` tag and build from that clean tagged checkout.
Verify `moeshift --version` before packaging. Mark alpha/beta GitHub Releases as
prereleases and official versions as full releases. The checker queries
[published releases in 50lo/moeshift](https://github.com/50lo/moeshift/releases).

The build example above disables HTTPS. To enable live release checks, configure
with `-DLLAMA_OPENSSL=ON` using the existing OpenSSL support (no new dependency is
introduced). Without HTTPS the server still starts and serves requests normally.

Release checks run in the public server's background task and can be disabled with
`"check-updates": false` at the JSON root (default: `true`, boolean only). Official
versions accept only newer official releases; betas accept newer betas and official
releases; alphas accept all three. Installing a more stable version narrows the channel.
Drafts and other prerelease suffixes are ignored. Notices on stderr link to the release;
Homebrew availability must be checked separately.

Attempts are cached for 24 hours in `$XDG_CACHE_HOME/moeshift/50lo/releases.json` or
`~/Library/Caches/moeshift/50lo/releases.json`. GitHub receives the public request and the
application version, but no model or configuration data. Network failures do not stop
the server. HTTP requests share a five-second budget; system DNS can take longer.

Focused notification checks:

```sh
cmake --build build --target test-moeshift-update
ctest --test-dir build -R '^test-moeshift-update$' --output-on-failure
```
