// Qwen4 chat template checks used by moeshift-agent: tool schemas and tool-call round trips.

#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include <nlohmann/json.hpp>

#include "chat.h"
#include "common.h"

using json = nlohmann::ordered_json;

static void test_qwen4_tool_schema() {
    // Schema probes must pass a tool mapping before the template reads message content.
    const common_chat_template tmpl(
        "{% for tool in tools %}{% if tool is not mapping %}"
        "{{ raise_exception('Expected a function schema dict') }}"
        "{% endif %}{% endfor %}{{ messages[0].content }}", "", "");
    assert(tmpl.original_caps().supports_string_content);
}

// A call must be written back as the model wrote it. Otherwise the next request does not match the
// live state and the server has to rewind, and tools get code with the wrong indentation.
static void test_qwen4_tool_arguments() {
    std::ifstream file("tests/qwen4.jinja");
    assert(file);
    const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto tmpls = common_chat_templates_init(/* model= */ nullptr, source);

    common_chat_msg user;
    user.role    = "user";
    user.content = "Fix it";
    common_chat_templates_inputs inputs;
    inputs.messages        = { user };
    inputs.enable_thinking = false;
    inputs.tools           = { { "edit", "Replace text", R"({"type": "object", "properties": {
        "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
        "required": ["path", "old", "new"]})" } };

    for (const std::string old_text : { "    a = 1\n    b = 2", "a = 1", " ", "\ta = 1\n", "\n    a = 1" }) {
        const std::string new_text = "    " + old_text + "\n        c = 3";
        const std::string reply =
            "<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n<parameter=old>\n" + old_text +
            "\n</parameter>\n<parameter=new>\n" + new_text + "\n</parameter>\n</function>\n</tool_call>";

        inputs.messages.resize(1);
        inputs.add_generation_prompt = true;
        const auto params = common_chat_templates_apply(tmpls.get(), inputs);
        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);
        auto message = common_chat_parse(reply, /* is_partial= */ false, parser_params);
        assert(message.tool_calls.size() == 1);
        const auto args = json::parse(message.tool_calls[0].arguments);
        if (args.at("old") != old_text || args.at("new") != new_text) {
            std::cerr << "expected " << json(old_text) << " and " << json(new_text) << ", got " << args << "\n";
            assert(false);
        }

        inputs.messages.push_back(message);
        inputs.add_generation_prompt = false;
        assert(common_chat_templates_apply(tmpls.get(), inputs).prompt.find(reply) != std::string::npos);
    }
}

int main() {
    test_qwen4_tool_schema();
    test_qwen4_tool_arguments();
    return 0;
}
