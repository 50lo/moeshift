# MoEShift

focuses on local inference
on Macs with Apple Silicon; see the [supported LLM architectures](docs/supported-architectures.md).

## Issues and pull requests

Use [50lo/moeshift](https://github.com/50lo/moeshift) for issues and pull requests.

## Benchmarks

Share benchmark results only within [50lo/moeshift](https://github.com/50lo/moeshift).

## Build and test

See [building from source](docs/build.md). Use the checks relevant to your change;
the native tests run through CTest. For router changes:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-router.py build/bin/moeshift
```

For runtime changes, also test with a real model when possible. State which
checks you ran and which require hardware or files you do not have.

## Commits

Use concise English commit subjects and separate unrelated changes.
For security reports, see [SECURITY.md](SECURITY.md).
