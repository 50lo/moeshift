// A small coding agent for the MoEShift server. See docs/agent.md.
//
// The conversation only ever grows at its end. The model has recurrent layers, so the server cannot
// rewind it: changing an earlier message means processing the whole conversation again.

#include "agent-tools.h"

#include <cpp-httplib/httplib.h>
#include <editline/readline.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

constexpr int max_context_tokens = 196608;
constexpr int max_reply_tokens = 4096;
constexpr int max_thinking_tokens = 1024;
constexpr int max_steps = 50;

const char * const instructions =
    "You are a coding agent in a terminal. Look at the relevant files before you change them and make small edits. "
    "Check your work by running the code or its tests. When the task is done, say what you changed in one or two sentences.";

volatile std::sig_atomic_t interrupted = 0;
volatile pid_t engine_pid = -1; // Only set for a server this process started.

bool is_interrupted() { return interrupted != 0; }

void on_interrupt(int) { interrupted = 1; }

[[noreturn]] void on_terminate(int signal) {
    if (engine_pid > 0) {
        kill(engine_pid, SIGTERM);
    }
    _exit(128 + signal);
}

// Progress goes to stderr, so that stdout holds only what the model says.
const bool styled = isatty(STDERR_FILENO);

void note(const std::string & text) {
    std::cerr << (styled ? "\r\033[K\033[2m" : "") << text << (styled ? "\033[0m" : "") << "\n";
}

void status(const std::string & text) {
    if (styled) {
        std::cerr << "\r\033[K\033[2m" << text << "\033[0m" << std::flush;
    }
}

struct options {
    std::string config;
    std::string model;
    std::string prompt;
    bool yes = false;
    bool thinking = true;
};

struct engine {
    std::string host;
    int port = 0;
    int timeout = 600;

    httplib::Client client() const {
        httplib::Client result(host, port);
        result.set_connection_timeout(2);
        result.set_read_timeout(timeout);
        return result;
    }

    bool healthy() const {
        auto request = client();
        request.set_read_timeout(2);
        const auto response = request.Get("/health");
        return response && response->status == 200;
    }

    void start(const std::string & config) const {
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> self(size);
        _NSGetExecutablePath(self.data(), &size);
        const auto binary = (fs::canonical(self.data()).parent_path() / "moeshift").string();
        const auto log = (fs::temp_directory_path() / "moeshift-agent-server.log").string();

        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&actions, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        posix_spawn_file_actions_adddup2(&actions, 1, 2);
        // An own process group: Ctrl-C stops a reply, not the server.
        posix_spawnattr_t attributes;
        posix_spawnattr_init(&attributes);
        posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
        posix_spawnattr_setpgroup(&attributes, 0);
        std::vector<std::string> args{binary, "--config", config};
        std::vector<char *> argv;
        for (auto & arg : args) {
            argv.push_back(arg.data());
        }
        argv.push_back(nullptr);
        pid_t pid = -1;
        const int rc = posix_spawn(&pid, binary.c_str(), &actions, &attributes, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attributes);
        if (rc != 0) {
            throw std::runtime_error("Cannot start " + binary + ": " + std::strerror(rc));
        }
        engine_pid = pid;
        const auto deadline = std::chrono::steady_clock::now() + 60s;
        while (!healthy()) {
            if (waitpid(pid, nullptr, WNOHANG) != 0) {
                engine_pid = -1;
                throw std::runtime_error("The server stopped while starting, see " + log);
            }
            if (is_interrupted() || std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("The server did not become ready, see " + log);
            }
            std::this_thread::sleep_for(100ms);
        }
    }

    ~engine() {
        const pid_t pid = engine_pid;
        if (pid <= 0) {
            return;
        }
        kill(pid, SIGTERM);
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        while (waitpid(pid, nullptr, WNOHANG) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                kill(pid, SIGKILL);
                waitpid(pid, nullptr, 0);
                break;
            }
            std::this_thread::sleep_for(50ms);
        }
        engine_pid = -1;
    }
};

struct reply {
    std::string content;
    std::string reasoning;
    json calls = json::array();
    std::string finish;
    json timings = json::object();
    std::string error;

    json message() const {
        json result = {{"role", "assistant"}, {"content", content}};
        if (!reasoning.empty()) {
            result["reasoning_content"] = reasoning;
        }
        if (!calls.empty()) {
            result["tool_calls"] = calls;
        }
        return result;
    }
};

// Streamed text of one reply: thinking is dimmed and kept off stdout.
struct printer {
    enum { nothing, thinking, text } last = nothing;

    void show(const std::string & piece, bool is_thinking) {
        if (piece.empty()) {
            return;
        }
        if (last == nothing) {
            status("");
        } else if (last == thinking && !is_thinking) {
            std::cerr << (styled ? "\033[0m" : "") << "\n";
        }
        if (is_thinking) {
            std::cerr << (styled ? "\033[2m" : "") << piece << std::flush;
        } else {
            std::cout << piece << std::flush;
        }
        last = is_thinking ? thinking : text;
    }

    void finish() {
        if (last == thinking) {
            std::cerr << (styled ? "\033[0m" : "") << "\n";
        } else if (last == text) {
            std::cout << std::endl;
        }
        last = nothing;
    }
};

void add_delta(reply & result, const json & delta, printer & output) {
    const auto text = [&](const json & object, const char * key) {
        return object.contains(key) && object.at(key).is_string() ? object.at(key).get<std::string>() : std::string();
    };
    const auto reasoning = text(delta, "reasoning_content"), content = text(delta, "content");
    result.reasoning += reasoning;
    result.content += content;
    output.show(reasoning, true);
    output.show(content, false);
    if (!delta.contains("tool_calls")) {
        return;
    }
    for (const auto & part : delta.at("tool_calls")) {
        const auto index = part.value("index", size_t(0));
        while (result.calls.size() <= index) {
            result.calls.push_back({{"id", ""}, {"type", "function"}, {"function", {{"name", ""}, {"arguments", ""}}}});
        }
        auto & call = result.calls[index];
        const auto append = [&](json & target, const std::string & piece) {
            target = target.get<std::string>() + piece;
        };
        append(call["id"], text(part, "id"));
        if (part.contains("function")) {
            append(call["function"]["name"], text(part.at("function"), "name"));
            append(call["function"]["arguments"], text(part.at("function"), "arguments"));
        }
        output.finish();
        status(call["function"]["name"].get<std::string>() + " " +
                std::to_string(call["function"]["arguments"].get_ref<const std::string &>().size()) + " characters");
    }
}

reply complete(const engine & server, const json & body) {
    reply result;
    printer output;
    std::string pending, raw;
    const auto on_event = [&](const std::string & line) {
        if (line.rfind("data: ", 0) != 0 || line == "data: [DONE]") {
            return;
        }
        const auto event = json::parse(line.substr(6), nullptr, false);
        if (event.contains("error")) {
            result.error = event.at("error").value("message", event.at("error").dump());
            return;
        }
        if (event.contains("prompt_progress")) {
            const auto & progress = event.at("prompt_progress");
            const int cached = progress.value("cache", 0);
            status("reading " + std::to_string(progress.value("processed", 0) - cached) + " of " +
                    std::to_string(progress.value("total", 0) - cached) + " new tokens");
        }
        if (event.contains("timings")) {
            result.timings = event.at("timings");
        }
        if (event.contains("choices") && !event.at("choices").empty()) {
            const auto & choice = event.at("choices").at(0);
            if (choice.contains("delta")) {
                add_delta(result, choice.at("delta"), output);
            }
            if (choice.contains("finish_reason") && choice.at("finish_reason").is_string()) {
                result.finish = choice.at("finish_reason").get<std::string>();
            }
        }
    };

    httplib::Request request;
    request.method = "POST";
    request.path = "/v1/chat/completions";
    request.headers = {{"Content-Type", "application/json"}, {"Accept", "text/event-stream"}};
    // Tool output can contain any bytes.
    request.body = body.dump(-1, ' ', false, json::error_handler_t::replace);
    request.content_receiver = [&](const char * data, size_t size, size_t, size_t) {
        if (raw.size() < 4096) {
            raw.append(data, size);
        }
        pending.append(data, size);
        size_t start = 0, end;
        while ((end = pending.find('\n', start)) != std::string::npos) {
            on_event(pending.substr(start, end - start));
            start = end + 1;
        }
        pending.erase(0, start);
        return !is_interrupted();
    };
    auto client = server.client();
    std::atomic<bool> done{false};
    // No data arrives while the server works on a long prompt, so Ctrl-C has to close the connection.
    std::thread watcher([&] {
        while (!done && !is_interrupted()) {
            std::this_thread::sleep_for(50ms);
        }
        if (!done) {
            client.stop();
        }
    });
    const auto response = client.send(request);
    done = true;
    watcher.join();
    output.finish();
    status("");
    if (!response) {
        result.error = "no reply from the server: " + httplib::to_string(response.error());
    } else if (response->status != 200) {
        const auto error = json::parse(raw, nullptr, false);
        result.error = "HTTP " + std::to_string(response->status) +
                (error.contains("error") ? ": " + error.at("error").value("message", "") : "");
    } else if (result.error.empty() && result.finish.empty()) {
        result.error = "the reply ended early";
    }
    return result;
}

bool valid_arguments(const json & calls) {
    for (const auto & call : calls) {
        if (!json::parse(call.at("function").at("arguments").get<std::string>(), nullptr, false).is_object()) {
            return false;
        }
    }
    return true;
}

void show_lines(const char * prefix, const std::string & text) {
    std::istringstream lines(text);
    std::string line;
    for (int count = 0; std::getline(lines, line); ++count) {
        if (count == 20) {
            note(std::string(prefix) + "...");
            return;
        }
        note(prefix + line);
    }
}

void show_call(const std::string & name, const json & args) {
    std::string text = name;
    for (const auto & item : args.items()) {
        if (item.key() != "old" && item.key() != "new" && item.key() != "content") {
            text += " " + (item.value().is_string() ? item.value().get<std::string>() : item.value().dump());
        }
    }
    note("* " + text);
    const auto show = [&](const char * prefix, const char * key) {
        if (args.contains(key) && args.at(key).is_string()) {
            show_lines(prefix, args.at(key).get<std::string>());
        }
    };
    show("  - ", "old");
    show("  + ", "new");
    show("  + ", "content");
}

struct session {
    const engine & server;
    const options & opts;
    const bool interactive;
    const int context_limit;
    bool allow_bash;
    int context = 0;
    json messages;

    session(const engine & server, const options & opts, bool interactive, int context_limit)
        : server(server), opts(opts), interactive(interactive), context_limit(context_limit), allow_bash(opts.yes) {
        reset();
    }

    void reset() {
        std::string system = std::string(instructions) + "\nWorking directory: " + fs::current_path().string();
        std::ifstream project("AGENTS.md");
        if (project) {
            system += "\n\nProject instructions from AGENTS.md:\n\n" +
                    std::string(std::istreambuf_iterator<char>(project), std::istreambuf_iterator<char>());
        }
        messages = json::array({{{"role", "system"}, {"content", system}}});
        context = 0;
    }

    bool approve() {
        if (allow_bash) {
            return true;
        }
        if (!interactive) {
            return false;
        }
        std::cerr << "  run it? [y]es, [a]lways, [N]o: " << std::flush;
        char answer[64];
        // Not readline: Ctrl-C has to end the question at once.
        if (read(STDIN_FILENO, answer, sizeof(answer)) < 2) {
            return false;
        }
        allow_bash = answer[0] == 'a';
        return answer[0] == 'y' || allow_bash;
    }

    std::string run_call(const json & call) {
        const auto name = call.at("function").at("name").get<std::string>();
        const auto args = json::parse(call.at("function").at("arguments").get<std::string>());
        show_call(name, args);
        if (is_interrupted()) {
            return "error: not run, stopped by the user";
        }
        if (name == "bash" && !approve()) {
            return interactive ? "error: the user did not allow this command"
                               : "error: bash needs --yes when there is no terminal to ask on";
        }
        const auto result = agent_run_tool(name, args, is_interrupted);
        show_lines("  ", result);
        return result;
    }

    void show_usage(const reply & answer) {
        const auto value = [&](const char * key) { return answer.timings.value(key, 0.0); };
        context = int(value("cache_n") + value("prompt_n") + value("predicted_n"));
        char text[160];
        std::snprintf(text, sizeof(text), "[context %d, read %.0f in %.1f s, wrote %.0f in %.1f s]", context,
                value("prompt_n"), value("prompt_ms") / 1000, value("predicted_n"), value("predicted_ms") / 1000);
        note(text);
    }

    // Work on one user message until the model stops calling tools. Returns whether it got there.
    bool run(const std::string & prompt) {
        messages.push_back({{"role", "user"}, {"content", prompt}});
        int cut_off = 0;
        for (int step = 0; step < max_steps; ++step) {
            if (context + max_reply_tokens > context_limit) {
                note("The context is full. Start a new conversation with /new.");
                return false;
            }
            const auto answer = complete(server, {
                {"model", opts.model}, {"messages", messages}, {"tools", agent_tool_definitions()},
                {"stream", true}, {"return_progress", true}, {"cache_prompt", true}, {"max_tokens", max_reply_tokens},
                {"chat_template_kwargs", {{"enable_thinking", opts.thinking}}},
                {"thinking_budget_tokens", max_thinking_tokens}});
            if (is_interrupted()) {
                note("[stopped]");
                return false;
            }
            if (!answer.error.empty()) {
                note("error: " + answer.error);
                return false;
            }
            show_usage(answer);
            if (answer.finish == "length" || !valid_arguments(answer.calls)) {
                // The server rejects a conversation with incomplete arguments, so leave the call out.
                auto kept = answer;
                kept.calls = json::array();
                messages.push_back(kept.message());
                if (++cut_off == 3) {
                    note("error: the model keeps writing replies that are too long");
                    return false;
                }
                messages.push_back({{"role", "user"}, {"content",
                        "Your reply was cut off because it was too long, and no tool was run. Continue in smaller steps."}});
                continue;
            }
            cut_off = 0;
            messages.push_back(answer.message());
            if (answer.calls.empty()) {
                return true;
            }
            for (const auto & call : answer.calls) {
                messages.push_back({{"role", "tool"}, {"tool_call_id", call.at("id")}, {"content", run_call(call)}});
            }
            if (is_interrupted()) {
                note("[stopped]");
                return false;
            }
        }
        note("Stopped after " + std::to_string(max_steps) + " steps. Say continue to go on.");
        return false;
    }
};

// A line that ends in a backslash continues on the next one.
bool read_prompt(std::string & prompt) {
    prompt.clear();
    while (true) {
        char * line = readline(prompt.empty() ? "> " : ". ");
        if (!line) {
            return false;
        }
        prompt += line;
        free(line);
        if (prompt.empty() || prompt.back() != '\\') {
            break;
        }
        prompt.back() = '\n';
    }
    if (!prompt.empty()) {
        add_history(prompt.c_str());
    }
    return true;
}

std::string default_config() {
    const char * xdg = std::getenv("XDG_CONFIG_HOME");
    const char * home = std::getenv("HOME");
    const fs::path base = xdg && *xdg ? fs::path(xdg) : fs::path(home ? home : "") / ".config";
    return (base / "moeshift/config.json").string();
}

int usage(int code) {
    (code ? std::cerr : std::cout) <<
        "Usage: moeshift-agent [options] [prompt]\n\n"
        "Works on code in the current directory with a local model. Without a prompt it reads\n"
        "prompts from the terminal: /new starts a new conversation, /quit or Ctrl-D leaves,\n"
        "Ctrl-C stops a reply. With a prompt, or one on stdin, it runs once and exits.\n\n"
        "  --config FILE   MoEShift configuration (default: the one moeshift uses)\n"
        "  --model ID      Model ID in that configuration (default: the first)\n"
        "  --no-thinking   Answer without thinking first\n"
        "  --yes           Run shell commands without asking\n";
    return code;
}
} // namespace

int main(int argc, char ** argv) {
    options opts;
    opts.config = default_config();
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            return usage(0);
        } else if (arg == "--yes") {
            opts.yes = true;
        } else if (arg == "--no-thinking") {
            opts.thinking = false;
        } else if ((arg == "--config" || arg == "--model") && i + 1 < argc) {
            (arg == "--config" ? opts.config : opts.model) = argv[++i];
        } else if (arg.rfind("--", 0) == 0) {
            return usage(2);
        } else {
            opts.prompt += (opts.prompt.empty() ? "" : " ") + arg;
        }
    }
    const bool interactive = opts.prompt.empty() && isatty(STDIN_FILENO);
    if (!interactive && opts.prompt.empty()) {
        opts.prompt.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        if (opts.prompt.empty()) {
            return usage(2);
        }
    }

    struct sigaction action = {};
    action.sa_handler = on_interrupt;
    sigaction(SIGINT, &action, nullptr);
    action.sa_handler = on_terminate;
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGHUP, &action, nullptr);
    signal(SIGPIPE, SIG_IGN);

    try {
        std::ifstream input(opts.config);
        if (!input) {
            throw std::runtime_error("Cannot open " + opts.config + ". Run moeshift once to create it, or use --config.");
        }
        const auto config = json::parse(input);
        const auto & models = config.at("models");
        if (opts.model.empty()) {
            opts.model = models.begin().key();
        }
        if (!models.contains(opts.model)) {
            throw std::runtime_error("No model " + opts.model + " in " + opts.config);
        }
        const int window = models.at(opts.model).at("args").value("ctx-size", max_context_tokens);

        engine server;
        server.host = config.at("host").get<std::string>();
        server.port = config.at("port").get<int>();
        server.timeout = config.value("timeout", server.timeout);
        if (!server.healthy()) {
            status("starting the server");
            server.start(opts.config);
            status("");
        }
        session chat(server, opts, interactive, std::min(window, max_context_tokens));
        if (!interactive) {
            return chat.run(opts.prompt) ? 0 : 1;
        }
        note(opts.model + " in " + fs::current_path().string());
        std::string prompt;
        while (read_prompt(prompt)) {
            interrupted = 0;
            if (prompt == "/quit" || prompt == "/exit") {
                break;
            } else if (prompt == "/new") {
                chat.reset();
            } else if (!prompt.empty()) {
                chat.run(prompt);
            }
            interrupted = 0;
        }
        return 0;
    } catch (const std::exception & e) {
        note(std::string("moeshift-agent: ") + e.what());
        return 1;
    }
}
