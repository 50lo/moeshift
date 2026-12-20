# Build MoEShift from source

Requires Apple Silicon, Apple Command Line Tools and CMake. Python 3.10+ is
needed for expert preparation and the Python checks. Use the existing GGUF
package dependencies; see `gguf-py/pyproject.toml`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build --target moeshift moeshift-agent -j 8
cmake --install build --component moeshift
```

This installs the server, the [coding agent](agent.md), default configuration and expert preparation
sources. Homebrew installs the wizard's Python environment automatically.
For a source install, activate a Python environment with the GGUF dependencies
before the first run. Run `~/.local/bin/moeshift` to set up Qwen4 and start the server. Future launches use the saved configuration directly.

For preparation from the source checkout:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ./gguf-py
.venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
.venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
```

`MODEL` must name the first GGUF shard and `EXPERTS` a new output directory.
Keep the original shards alongside the generated files.

## Focused native checks

```sh
cmake --build build --target test-les-protected-cache test-les-active-ranges \
  test-metal-moe-phases test-indexer-keys test-kv-grow test-kv-state-compat \
  test-metal-hc-fusion test-metal-qwen4 test-ssd-rows test-recurrent-reset -j 8
ctest --test-dir build -R '^(test-les-protected-cache|test-les-active-ranges|test-metal-moe-phases|test-indexer-keys|test-kv-grow|test-metal-hc-fusion|test-metal-qwen4|test-ssd-rows|test-kv-state-compat|test-recurrent-reset)$' --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-router.py build/bin/moeshift
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-agent.py build/bin/moeshift-agent
.venv/bin/python tests/test-moeshift-onboarding.py
.venv/bin/python tests/test-moeshift-inference.py build/bin
```

Real-model validation is separate from these focused checks. The parent-lifetime
check takes the executable and a model configuration:

```sh
python3 tests/test-moeshift-parent.py build/bin/moeshift "$HOME/.config/moeshift/config.json"
```

## Additional tools

To build the standalone completion and image tools for local diagnosis:

```sh
cmake --build build --target llama-completion llama-mtmd-cli -j 8
```

See the [Qwen4 image setup](../configs/README.md#images-with-qwen4) for the
matching projector. A separate build with `-DGGML_METAL=OFF` can exercise
CPU-only paths. SSD expert streaming requires Metal.

The offline inference check creates a temporary synthetic Qwen4 GGUF with
full and recurrent attention layers. It verifies chat, completions and
live follow-up reuse with CPU and requested GPU offload, then removes the
fixture. Pass a reference `llama-completion` executable as a second
argument to compare deterministic output. The test uses generated weights.

`tests/test-kv-state-compat.hex` contains one baseline M-RoPE cell (position 5,
spatial x=7/y=11, sequence 0) and F32 K/V rows. It was accepted and reproduced
byte-for-byte by upstream `96bbf61`; the regression test covers whole-context
and single-sequence restores and the existing Qwen4Exp extended layout.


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
