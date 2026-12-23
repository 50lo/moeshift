# Build Lode from source

## macOS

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
cmake --install build --component lode
```

The build contains `lode-server`, `lode` and the tests. The install
step copies the server, the [coding agent](agent.md), the default
configuration and the setup and expert preparation scripts. The setup wizard
runs with `python3` from `PATH`, so activate a Python environment with the
GGUF dependencies before the first run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ./gguf-py
source .venv/bin/activate
~/.local/bin/lode-server
```

The first run sets up Qwen4 and starts the server. Later launches use the
saved configuration directly. To prepare experts by hand from the checkout:

```sh
.venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
.venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
```

`MODEL` must name the first GGUF shard and `EXPERTS` a new output directory.
Keep the original shards alongside the generated files.

## Linux agent

On Linux, CMake builds only the `lode` coding agent. It needs a C++17 compiler,
CMake, libcurl 7.85 or later and libedit development headers. The server and
its model stay on an Apple Silicon Mac, and automatic server launch is a
macOS feature. Build and install the Linux agent manually.

On Debian 13, run these commands from the checkout:

```sh
sudo apt install build-essential cmake libcurl4-openssl-dev libedit-dev python3
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
python3 tests/test-lode-agent.py build/bin/lode
cmake --install build --component lode --prefix "$HOME/.local"
```

Start [a network-accessible Lode server](../configs/README.md#serve-other-machines)
on the Mac. From a project directory on Linux, connect with
`~/.local/bin/lode --server http://your-mac:8080`. The agent needs no local
model files or configuration for this.

## Checks

These macOS checks need no model unless noted. The native tests cover the Qwen4 Metal
kernels, SSD expert streaming, the expert caches, context growth and state,
and the chat template and tool-call parsing that the agent relies on
(see [tool calls](tool-calls.md#checks)). The Metal tests use the GPU.

```sh
ctest --test-dir build --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-lode-router.py build/bin/lode-server
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-lode-agent.py build/bin/lode
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-benchmarks.py
.venv/bin/python tests/test-lode-onboarding.py
.venv/bin/python tests/test-lode-inference.py build/bin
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
python3 tests/test-lode-parent.py build/bin/lode-server "$HOME/.config/lode/config.json"
```

## Personal Apple Silicon installs from S3

These two scripts install a prebuilt Lode and the prepared Qwen4 model on
other Macs from an S3-compatible bucket. A source build does not need them:
without a configuration, `lode-server` runs the setup wizard, which downloads the
model from Hugging Face and prepares the experts.

The release Mac needs Python, the GGUF Python dependencies, the AWS CLI, CMake
and the Apple compiler. `scripts/release-lode-personal.py` reads the S3
HTTPS endpoint, region and write credentials from the ignored `.env`
(`S3_URL`, `S3_REGION`, `S3_KEY_ID`, `S3_ACCESS_KEY`). The bucket
(`moeshift-agent` unless `--bucket` says otherwise) must be anonymously
readable.

### Publish the model

Run this once, and again only when the weights or the packed format change.
It reads the prepared model from the standard model library; pass
`--model-dir` if the files are elsewhere.

```sh
python3 scripts/release-lode-personal.py --publish-model
```

It verifies the local shards and experts, then uploads the two shards, the
41 packed layers and the expert manifest. The published manifest has the
placeholder `@MODEL_DIR@` in place of the local GGUF paths. Last, it uploads
`files.tsv`, which lists each file's size and SHA-256.

The publisher uses 256 MiB multipart parts for the large GGUF shards. This
keeps VersityGW's per-part metadata small enough for the homelab's ext4
volume. The setting applies only to this script's uploads.

### Publish a release

Repeat this for every app or configuration update. Commit first: `--upload`
refuses to run with tracked changes, so each release matches a commit.

```sh
python3 scripts/release-lode-personal.py --upload
```

It builds a portable Release binary (`GGML_NATIVE=OFF`, static libraries,
embedded Metal library) and packs `bin/lode-server`, `bin/lode`,
`config.json` and `release.txt` (version, commit and build time) into
`releases/lode-<version>-darwin-arm64.tar.gz`, next to a `.sha256` file.
`config.json` is `configs/lode.json` with the model paths replaced by
`@MODEL_DIR@`; pass `--config FILE` to ship another configuration. Last, it
replaces `install.sh` at the bucket root. The release stops if the published
`files.tsv` is missing or has no checksums. Without `--upload`, the script
builds the same archive and an `install.sh` that installs it from
`build/personal-release`.

### Install or update a Mac

Run the published installer. It needs only stock macOS tools.

```sh
installer=$(mktemp)
curl -fsSLo "$installer" 'https://S3_HOST/moeshift-agent/install.sh' &&
  /bin/bash "$installer"
rm -f "$installer"
```

The installer:

1. Downloads the model into `~/.lode/models/qwen4-35b-a3b-rco-gsq-iq3-xxs`,
   the folder the wizard uses. Each file downloads to a `.lode-part` file,
   resumes after an interruption, and takes its real name only after its
   SHA-256 matches. Verified files are listed in `.installed-files.tsv` in that
   folder and are skipped by later updates; a file that is not listed, such as
   one the wizard made, is hashed once. The expert manifest is written with the
   local model folder in place of `@MODEL_DIR@`, as the wizard would write it.
2. Downloads the release archive, checks its SHA-256 and unpacks it into a new
   folder under `~/.local/lib/lode-personal`.
3. Replaces `${XDG_CONFIG_HOME:-~/.config}/lode/config.json` with the
   release's configuration, without prompting.
4. Points `current` at the new release and `~/.local/bin/lode-server` and
   `~/.local/bin/lode` at its binaries, keeps the replaced release as
   `previous` and deletes older ones.
5. Adds `~/.local/bin` to `PATH` in `~/.zprofile` when zsh is the login shell
   and the folder is not on `PATH`.

On a Mac installed before the rename from MoEShift, the installer first moves
`~/.moeshift/models/qwen4-35b-a3b-rco-gsq-iq3-xxs` to the new folder and
fetches the expert manifest again, removes the old `moeshift` and
`moeshift-agent` commands and `~/.local/lib/moeshift-personal`, and reports the
old configuration folder, which it leaves in place.

Afterwards, run `lode` in a project. It reads the configuration and
starts the server itself. A running server keeps the old version: the
installer says so, and `pkill -x lode-server` stops it.

`/bin/bash "$installer" ARCHIVE` installs another archive, given as an HTTPS
URL or an absolute path, with its `.sha256` file beside it.
`/bin/bash "$installer" --rollback` switches back to the previous release and
its configuration. If an install fails, fix the reported cause and run the
installer again; it continues from the files already verified.

## Application version

`lode-server --version` prints the application version from `lode-version.txt`.
This filename deliberately avoids shadowing the C++ `<version>` header on macOS.
Source archives use that version directly. Git checkouts whose HEAD is not exactly
`v<version>` or have tracked modifications append `-dev` and the short commit,
such as `0.1.0-alpha.8-dev+57d1efa`, plus `.dirty` when tracked files are
modified. Reconfigure CMake after changing tags or checkout state. Existing
upstream build numbers remain independent of the Lode application version.
