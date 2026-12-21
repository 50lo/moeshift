## gguf

Python package for reading and writing [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
files, vendored from llama.cpp. MoEShift uses it to prepare and verify Qwen4
expert files (`tools/moe/experts.py`) and to build synthetic GGUF fixtures in
the Python tests.

```sh
python3 -m pip install ./gguf-py
gguf-dump /path/to/model.gguf
```
