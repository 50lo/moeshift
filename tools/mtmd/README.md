# Multimodal utilities

MoEShift uses the bundled `libmtmd` library to encode inline images with a
vision projector and pass the resulting embeddings to the Qwen4 language
model. The projector is a separate GGUF file and must match the language
model.

See the [Qwen4 image setup](../../configs/README.md#images-with-qwen4) for
the projector and an HTTP request example. See
[the build guide](../../docs/build.md#additional-tools) for the standalone
`llama-mtmd-cli` diagnostic tool.
