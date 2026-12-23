// A small coding agent for the Lode server. See docs/agent.md.
//
// The conversation only ever grows at its end. The model has recurrent layers, so the server cannot
// rewind it: changing an earlier message means processing the whole conversation again.

#include "agent-tools.h"

#include <curl/curl.h>
#include <editline/readline.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
extern char ** environ;
#endif

#include <unistd.h>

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
#ifdef __APPLE__
volatile pid_t engine_pid = -1; // Only set for a server this process started.
#endif

bool is_interrupted() { return interrupted != 0; }

void on_interrupt(int) { interrupted = 1; }

[[noreturn]] void on_terminate(int signal) {
#ifdef __APPLE__
    if (engine_pid > 0) {
        kill(engine_pid, SIGTERM);
    }
#endif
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
    std::string server; // Empty: the server of the configuration, on this machine.
    bool yes = false;
    bool thinking = true;
};

struct http_result {
    long status = 0;    // 0: no reply
    std::string error;  // Why there was none.
};

// One request with libcurl, which is part of macOS and handles https. on_data gets the body as it
// arrives. idle_s is the longest pause without data, as the server's own timeout counts it.
http_result http_request(const std::string & url, const std::string * body, int connect_s, int idle_s,
                         const std::function<void(const char *, size_t)> & on_data, bool interruptible) {
    http_result result;
    CURL * easy = curl_easy_init();
    CURLM * multi = curl_multi_init();
    if (!easy || !multi) {
        result.error = "cannot set up the connection";
        return result;
    }
    curl_slist * headers = nullptr;
    char message[CURL_ERROR_SIZE] = "";
    curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
    curl_easy_setopt(easy, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(easy, CURLOPT_NOPROXY, "*");
    curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT, long(connect_s));
    curl_easy_setopt(easy, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(easy, CURLOPT_LOW_SPEED_TIME, long(idle_s));
    curl_easy_setopt(easy, CURLOPT_ERRORBUFFER, message);
    curl_easy_setopt(easy, CURLOPT_WRITEDATA, &on_data);
    curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION,
            +[](char * data, size_t size, size_t count, void * target) -> size_t {
                (*static_cast<const std::function<void(const char *, size_t)> *>(target))(data, size * count);
                return size * count;
            });
    if (body) {
        // No "Expect: 100-continue": a large conversation would wait a second for it.
        headers = curl_slist_append(headers, "Content-Type: application/json");
        headers = curl_slist_append(headers, "Accept: text/event-stream");
        headers = curl_slist_append(headers, "Expect:");
        curl_easy_setopt(easy, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body->data());
        curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(body->size()));
    }
    curl_multi_add_handle(multi, easy);
    // No data arrives while the server works on a long prompt, so Ctrl-C is checked between waits.
    int running = 1;
    bool stopped = false;
    while (running && !stopped) {
        if (curl_multi_perform(multi, &running) != CURLM_OK || (running && curl_multi_poll(multi, nullptr, 0, 50, nullptr) != CURLM_OK)) {
            break;
        }
        stopped = interruptible && is_interrupted();
    }
    int left = 0;
    const CURLMsg * done = stopped ? nullptr : curl_multi_info_read(multi, &left);
    if (stopped) {
        result.error = "stopped";
    } else if (!done || done->msg != CURLMSG_DONE) {
        result.error = "the connection failed";
    } else if (done->data.result != CURLE_OK) {
        result.error = *message ? message : curl_easy_strerror(done->data.result);
    }
    if (result.error.empty()) {
        curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &result.status);
    }
    curl_multi_remove_handle(multi, easy);
    curl_multi_cleanup(multi);
    curl_easy_cleanup(easy);
    curl_slist_free_all(headers);
    return result;
}

// "mini", "mini:8080", "http://mini:8080" and "https://lode.example/v1" all name a server. A name
// without a scheme is http, and without a port it gets the configured one.
std::string server_url(const std::string & text, int default_port) {
    const bool bare = text.find("://") == std::string::npos;
    CURLU * url = curl_url();
    char * part = nullptr;
    std::string result;
    const auto get = [&](CURLUPart what, unsigned flags = 0) {
        std::string value;
        if (curl_url_get(url, what, &part, flags) == CURLUE_OK) {
            value = part;
            curl_free(part);
        }
        return value;
    };
    if (url && curl_url_set(url, CURLUPART_URL, ((bare ? "http://" : "") + text).c_str(), 0) == CURLUE_OK) {
        const auto scheme = get(CURLUPART_SCHEME);
        if (scheme == "http" || scheme == "https") {
            if (bare && get(CURLUPART_PORT).empty()) {
                curl_url_set(url, CURLUPART_PORT, std::to_string(default_port).c_str(), 0);
            }
            curl_url_set(url, CURLUPART_QUERY, nullptr, 0);
            curl_url_set(url, CURLUPART_FRAGMENT, nullptr, 0);
            result = get(CURLUPART_URL);
        }
    }
    curl_url_cleanup(url);
    if (result.empty()) {
        throw std::runtime_error("--server needs a host name, host:port or an http:// or https:// URL, not " + text);
    }
    // The API paths are added to the base, with or without the /v1 that clients usually put there.
    while (result.back() == '/') {
        result.pop_back();
    }
    if (result.size() > 3 && result.compare(result.size() - 3, 3, "/v1") == 0) {
        result.erase(result.size() - 3);
    }
    return result;
}

struct engine {
    std::string url; // Without a trailing slash or /v1.
    int timeout = 600;

    bool healthy() const {
        return http_request(url + "/health", nullptr, 2, 2, [](const char *, size_t) {}, false).status == 200;
    }

    // Read the running server's model ID for the OpenAI-compatible request.
    std::string model_id() const {
        std::string text;
        const auto response = http_request(url + "/v1/models", nullptr, 2, 10,
                [&](const char * data, size_t size) { text.append(data, size); }, false);
        const auto list = json::parse(text, nullptr, false);
        if (response.status == 200 && list.is_object() && list.contains("data") && list.at("data").is_array() && list.at("data").size() == 1 &&
                list.at("data").at(0).contains("id") && list.at("data").at(0).at("id").is_string()) {
            return list.at("data").at(0).at("id").get<std::string>();
        }
        throw std::runtime_error("The server at " + url + " must list exactly one model.");
    }

#ifdef __APPLE__
    void start(const std::string & config) const {
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> self(size);
        _NSGetExecutablePath(self.data(), &size);
        const auto binary = (fs::canonical(self.data()).parent_path() / "lode-server").string();
        const auto log = (fs::temp_directory_path() / "lode-server.log").string();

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
#endif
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

    // Tool output can contain any bytes.
    const auto text = body.dump(-1, ' ', false, json::error_handler_t::replace);
    const auto response = http_request(server.url + "/v1/chat/completions", &text, 5, server.timeout,
            [&](const char * data, size_t size) {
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
            }, true);
    output.finish();
    status("");
    if (response.status == 0) {
        result.error = "no reply from the server: " + response.error;
    } else if (response.status != 200) {
        const auto error = json::parse(raw, nullptr, false);
        result.error = "HTTP " + std::to_string(response.status) +
                (error.is_object() && error.contains("error") ? ": " + error.at("error").value("message", "") : "");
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
                               : "error: bash needs --yolo or --yes when there is no terminal to ask on";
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
    return (base / "lode/config.json").string();
}

int usage(int code) {
    (code ? std::cerr : std::cout) <<
        "Usage: lode [options] [prompt]\n\n"
        "Works on code in the current directory with a local model. Without a prompt it reads\n"
        "prompts from the terminal: /new starts a new conversation, /quit or Ctrl-D leaves,\n"
        "Ctrl-C stops a reply. With a prompt, or one on stdin, it runs once and exits.\n\n"
        "  --config FILE   Lode configuration (default: the one lode-server uses)\n"
        "  --server URL    Use a running server on another machine: a host name, host:port,\n"
        "                  or an http:// or https:// URL. The agent does not start this server.\n"
        "  --no-thinking   Answer without thinking first\n"
        "  --yolo, --yes   Run shell commands without asking\n";
    return code;
}
} // namespace

int main(int argc, char ** argv) {
    options opts;
    opts.config = default_config();
    bool explicit_config = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            return usage(0);
        } else if (arg == "--yolo" || arg == "--yes") {
            opts.yes = true;
        } else if (arg == "--no-thinking") {
            opts.thinking = false;
        } else if ((arg == "--config" || arg == "--server") && i + 1 < argc) {
            explicit_config |= arg == "--config";
            (arg == "--config" ? opts.config : opts.server) = argv[++i];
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

    curl_global_init(CURL_GLOBAL_DEFAULT);
    try {
        // A machine that only runs the agent needs no configuration of its own.
        json config = json::object();
        std::ifstream input(opts.config);
        if (input) {
            config = json::parse(input);
        } else if (opts.server.empty() || explicit_config) {
            throw std::runtime_error("Cannot open " + opts.config + ". Use --config or connect to a running instance with --server.");
        }
        int window = max_context_tokens;
        engine server;
        // 2,400 s is the timeout of the bundled server configuration.
        server.timeout = config.value("timeout", config.empty() ? 2400 : server.timeout);
        if (opts.server.empty()) {
            const auto & models = config.at("models");
            if (!models.is_object() || models.size() != 1) {
                throw std::runtime_error("Expected exactly one model in " + opts.config);
            }
            const auto model = models.begin();
            opts.model = model.key();
            window = model.value().at("args").value("ctx-size", max_context_tokens);
            const auto host = config.at("host").get<std::string>();
            // A server that listens on all interfaces is reached on this machine.
            const bool any = host == "0.0.0.0" || host == "::";
            server.url = "http://" + (any ? "127.0.0.1" : host.find(':') != std::string::npos ? "[" + host + "]" : host) +
                    ":" + std::to_string(config.at("port").get<int>());
        } else {
            server.url = server_url(opts.server, config.value("port", 8080));
        }
        if (!server.healthy()) {
            if (!opts.server.empty()) {
                throw std::runtime_error("No Lode server answers at " + server.url + ". Start lode-server there first.");
            }
#ifdef __APPLE__
            status("starting the server");
            server.start(opts.config);
            status("");
#else
            throw std::runtime_error("No Lode server answers at " + server.url + ". Use --server to connect to a running instance.");
#endif
        }
        if (!opts.server.empty()) {
            opts.model = server.model_id();
        }
        session chat(server, opts, interactive, std::min(window, max_context_tokens));
        if (!interactive) {
            return chat.run(opts.prompt) ? 0 : 1;
        }
        note(opts.model + " in " + fs::current_path().string() + (opts.server.empty() ? "" : " on " + server.url));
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
        note(std::string("lode: ") + e.what());
        return 1;
    }
}
