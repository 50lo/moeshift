# Qwen4 tool calls

`moeshift-agent` sends OpenAI-compatible chat requests with `tools`, streams
the reply and runs the tool calls it gets back. This page describes how the
server turns those requests into a Qwen4 prompt and parses the model's output.

## Request

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-rco-gsq-iq3-xxs",
    "messages": [{"role": "user", "content": "Use the lookup tool for item A."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "lookup",
        "description": "Look up a catalog item by ID.",
        "parameters": {
          "type": "object",
          "properties": {"id": {"type": "string"}},
          "required": ["id"]
        }
      }
    }]
  }'
```

The model ID must match the JSON configuration. The client appends each
result as a `tool` message with the matching `tool_call_id`. The agent also
sends `chat_template_kwargs.enable_thinking` and `thinking_budget_tokens`; see
[the agent](agent.md) for its limits.

## Format

The chat template comes from the GGUF. A copy of it is the test fixture
[tests/qwen4.jinja](../tests/qwen4.jinja). A reply has the form:

```text
<think>reasoning</think>content
<tool_call>
<function=edit>
<parameter=path>
a.py
</parameter>
</function>
</tool_call>
```

The generation prompt ends with `<|im_start|>assistant\n<think>`, so the
model writes its reasoning first.

## Parsing

`common_chat_templates_apply_jinja()` in [common/chat.cpp](../common/chat.cpp)
renders the template and hands it to the differential autoparser in
[common/chat-auto-parser-generator.cpp](../common/chat-auto-parser-generator.cpp)
and [common/chat-diff-analyzer.cpp](../common/chat-diff-analyzer.cpp). The
autoparser renders the template with and without reasoning, content and tool
calls and derives the markers from the differences. From them it builds:

- a PEG parser ([common/chat-peg-parser.cpp](../common/chat-peg-parser.cpp))
  that splits streamed output into reasoning, content and tool calls, also
  for partial output;
- a lazy grammar that starts at `<tool_call>` and constrains the call to the
  declared tools and parameter schemas
  ([common/json-schema-to-grammar.cpp](../common/json-schema-to-grammar.cpp)).

The conversation only grows at its end because Qwen4 has recurrent layers.
A tool call that goes back to the server must therefore render exactly as the
model wrote it, including leading spaces in arguments. Otherwise the next
request does not match the live state and the server has to process the
conversation again.

## Checks

These tests need no model:

| Test | Covers |
|---|---|
| `test-chat-template` | Tool schemas and the round trip of tool-call arguments through the Qwen4 template |
| `test-chat` | OpenAI message conversion, Qwen4 generation prompts, reasoning and tool-call parsing |
| `test-chat-auto-parser` | Diff and marker helpers of the autoparser |
| `test-chat-peg-parser`, `test-peg-parser` | PEG parser primitives used for streamed output |
| `test-json-schema-to-grammar`, `test-grammar-*`, `test-llama-grammar` | Grammars generated for tool parameters |
| `test-reasoning-budget` | The thinking budget the agent sets |
| `tests/test-moeshift-agent.py` | The agent against a scripted server |

Run them as described in [build.md](build.md#checks).
