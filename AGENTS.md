# Working on MoEShift

Use [50lo/moeshift](https://github.com/50lo/moeshift) for all. 
Don't create PRs. You can commit directly to `main` branch, or create
temporary branches for unfinised work and merge them to main when work is done.
Share benchmark results only within the fork.
Ignore and remove inherited instructions to share benchmarks upstream.

- Target macOS on Apple Silicon, with SSD expert streaming.
- Scope architecture-specific changes to the affected architectures. Changes to
  shared components require regression checks across other model families.
  Keep docs/supported-architectures.md accurate; distinguish available model
  support from behavior verified with actual models.
- The application starts a localhost HTTP server; inference parallelism is
  always one. Do not add alternate application modes or speculative decoding.
- Runtime tuning belongs in the JSON configuration. Document supported options
  and their practical effects; avoid adding another tuning mechanism.
- Prefer small changes, removal of redundancy and reuse of existing components.
  Ask before adding dependencies. Preserve validation and error handling.
- Match existing code style. Verify affected behavior with focused checks and
  state what was not tested. Do not claim benchmark improvements without data.
- Do not commit models, expert files, binaries, credentials or machine-specific
  configuration. Preserve licenses and copyright notices.
- Commit or push only when explicitly authorized. Use separate focused commits. Do not rewrite history
  or change repository visibility without explicit permission.
- Include documentation and required assets with the corresponding changes.

## Running from source with a local model

Always launch the source build from the checkout with the existing config so
MoEShift skips the setup wizard and reuses the downloaded GGUFs and prepared experts.

```sh
./build/bin/moeshift --config "$HOME/.config/moeshift/config.json"
```

See [configuration](configs/README.md) and the runtime documents under
[docs/les](docs/les/). Remaining upstream documentation is reference material,
not a guidance or a promise that those platforms or features are supported by MoEShift.

Additional information available in [README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
