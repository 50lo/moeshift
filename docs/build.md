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

## Personal Apple Silicon installs from S3

The release Mac needs Python, the existing GGUF Python dependencies, the
AWS CLI, CMake and the Apple compiler. First publish the Qwen4 GGUF shards
and already-prepared experts from the standard model library. Pass
`--model-dir` if those files are elsewhere.

```sh
python3 scripts/release-moeshift-personal.py --publish-model
```

This verifies the local model and experts and uploads the two shards, expert
manifest and packed layers as separate objects. It publishes the file-size
inventory after verifying anonymous access to each object. The bucket policy
makes these model objects **anonymously readable**. Keep the model prefix
stable for this set of files. Use a new prefix when replacing the weights
or packed format.

Publish the engine and agent separately. Repeat this command for app updates.

```sh
python3 scripts/release-moeshift-personal.py --upload
```

Use `--upload` to publish the timestamped archive and replace `install.sh`
in the `moeshift-agent` bucket. It reads the published inventory and uploads
only the app bundle and installer. The publisher reads the S3 HTTPS
endpoint, region and write credentials from the ignored `.env`. Omit
`--upload` to build a local archive using the local model inventory.

On the destination Mac, download the published installer and run it in one
command with stock macOS tools. Substitute the public installer URL printed
by the release.

```sh
installer=$(mktemp)
curl -fsSLo "$installer" 'https://S3_HOST/moeshift-agent/install.sh' &&
  /bin/bash "$installer"
rm -f "$installer"
```

This replaces the commands in `~/.local/bin` and the active JSON profile in
`${XDG_CONFIG_HOME:-~/.config}/moeshift/config.json` without prompting. The
installed default profile uses the bundled Qwen4 settings and points to the
normal model library in `~/.moeshift/models`. It uses a 192K window and a
2,400-second timeout. First use of either command fetches missing packed
files over HTTPS without S3 credentials. It reuses files of the expected
size and resumes partial downloads. The engine reads a separate portable
expert manifest beside the packed layers. Installation leaves existing
model files and the wizard's original manifest in place. No model downloads
or expert preparation run during install.

Keep `~/.local/bin` on your shell's `PATH`, or run the commands by absolute
path. Restart a running server after an update to load the new binary and
profile.

## Application version

`moeshift --version` prints the application version from `moeshift-version.txt`.
This filename deliberately avoids shadowing the C++ `<version>` header on macOS.
Source archives use that version directly. Git checkouts whose HEAD is not exactly
`v<version>` or have tracked modifications append `-dev` and the short commit,
such as `0.1.0-alpha.8-dev+57d1efa`, plus `.dirty` when tracked files are
modified. Reconfigure CMake after changing tags or checkout state. Existing
upstream build numbers remain independent of the MoEShift application version.
