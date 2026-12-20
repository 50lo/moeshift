#pragma once

#include <nlohmann/json.hpp>

#include <functional>
#include <string>

// Ordered: the server renders the keys in the order they are sent. Another order would change
// the prompt and lose the cached conversation.
using json = nlohmann::ordered_json;

// Tool schemas in the OpenAI format. They are part of every prompt, so keep them short.
json agent_tool_definitions();

// Run one tool call in the current directory. Failures are returned as text for the model.
std::string agent_run_tool(const std::string & name, const json & args, const std::function<bool()> & cancelled);
