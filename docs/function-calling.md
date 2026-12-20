# Qwen4 function calling

Start the MoEShift server with the existing Qwen4 configuration. Send an
OpenAI-compatible chat request with the tools the client can run. The server
returns tool calls for the client to execute. The client then appends each
result as a `tool` message with the corresponding `tool_call_id`.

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

The alias must match the JSON configuration. For a working multi-turn client
with streamed tool calls, see [the coding agent](agent.md).
