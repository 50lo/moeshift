#include "agent-tools.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;

namespace {
namespace fs = std::filesystem;

// Every byte returned here is processed by the model at 100 to 200 tokens per second.
constexpr size_t max_output_bytes = 8000;
constexpr size_t max_line_bytes = 400;
constexpr int default_read_lines = 200;
constexpr int max_search_matches = 50;
constexpr int default_timeout_s = 120;

struct tool_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Keep both ends: a command usually names the problem first and sums up last.
std::string clip(const std::string & text, size_t limit = max_output_bytes) {
    if (text.size() <= limit) {
        return text;
    }
    return text.substr(0, limit / 2) + "\n[" + std::to_string(text.size() - limit) + " bytes left out]\n" +
            text.substr(text.size() - limit / 2);
}

std::string text_arg(const json & args, const char * key) {
    if (!args.contains(key) || !args.at(key).is_string()) {
        throw tool_error(std::string("missing string argument: ") + key);
    }
    return args.at(key).get<std::string>();
}

int int_arg(const json & args, const char * key, int fallback) {
    if (!args.contains(key) || args.at(key).is_null()) {
        return fallback;
    }
    // The model writes arguments as text, so a number can arrive as a string.
    const auto & value = args.at(key);
    try {
        const int number = value.is_string() ? std::stoi(value.get<std::string>()) : value.get<int>();
        if (number >= 1) {
            return number;
        }
    } catch (const std::exception &) {}
    throw tool_error(std::string(key) + " must be a positive integer");
}

std::string read_file(const std::string & path) {
    if (fs::is_directory(path)) {
        throw tool_error(path + " is a directory");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw tool_error("cannot open " + path + ": " + std::strerror(errno));
    }
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

// Only bash, which asks first, can change files outside the directory the agent was started in.
void write_file(const std::string & path, const std::string & text) {
    const auto root = fs::weakly_canonical(fs::current_path());
    const auto target = fs::weakly_canonical(fs::absolute(path));
    const auto inside = std::mismatch(root.begin(), root.end(), target.begin(), target.end()).first == root.end();
    if (!inside || target == root) {
        throw tool_error(path + " is outside the working directory");
    }
    fs::create_directories(target.parent_path());
    std::ofstream output(target, std::ios::binary | std::ios::trunc);
    output << text;
    output.close();
    if (!output) {
        throw tool_error("cannot write " + path + ": " + std::strerror(errno));
    }
}

struct process_result {
    std::string output;
    std::string note; // why the process did not end by itself
    int status = 0;
};

process_result run_process(const std::vector<std::string> & args, int timeout_s, const std::function<bool()> & cancelled) {
    int fds[2];
    if (pipe(fds) != 0) {
        throw tool_error(std::string("pipe: ") + std::strerror(errno));
    }
    fcntl(fds[0], F_SETFL, O_NONBLOCK);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, fds[1], 1);
    posix_spawn_file_actions_adddup2(&actions, fds[1], 2);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);
    // An own process group, so that stopping the command also stops what it started.
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attributes, 0);
    std::vector<char *> argv;
    for (const auto & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, argv[0], &actions, &attributes, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    close(fds[1]);
    if (rc != 0) {
        close(fds[0]);
        throw tool_error("cannot start " + args[0] + ": " + std::strerror(rc));
    }

    process_result result;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    const auto drain = [&] {
        char buffer[16384];
        ssize_t count;
        while ((count = read(fds[0], buffer, sizeof(buffer))) > 0) {
            result.output.append(buffer, count);
            // Keep a bounded tail of endless output; clip() reports on what is left.
            if (result.output.size() > 64 * max_output_bytes) {
                result.output.erase(max_output_bytes, result.output.size() - 32 * max_output_bytes);
            }
        }
    };
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
        pollfd ready{fds[0], POLLIN, 0};
        poll(&ready, 1, 50);
        drain();
        if (ready.revents & POLLHUP) {
            usleep(10000); // Output is closed but the process still runs.
        }
        if (cancelled()) {
            result.note = "stopped by the user";
        } else if (std::chrono::steady_clock::now() >= deadline) {
            result.note = "stopped after " + std::to_string(timeout_s) + " s";
        }
        if (!result.note.empty()) {
            kill(-pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            break;
        }
    }
    kill(-pid, SIGKILL); // Background processes would otherwise outlive the call.
    drain();
    close(fds[0]);
    result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    return result;
}

std::string tool_read(const json & args) {
    const auto path = text_arg(args, "path");
    const int first = int_arg(args, "offset", 1);
    const int limit = int_arg(args, "limit", default_read_lines);
    std::istringstream lines(read_file(path));
    std::string line, text;
    int number = 0, last = 0;
    while (std::getline(lines, line)) {
        ++number;
        if (number < first || number >= first + limit || text.size() > max_output_bytes) {
            continue; // Only count the remaining lines.
        }
        text += clip(line, max_line_bytes) + "\n";
        last = number;
    }
    if (number == 0) {
        return "[empty file]";
    }
    if (last == 0) {
        throw tool_error(path + " has only " + std::to_string(number) + " lines");
    }
    if (first > 1 || last < number) {
        text += "[lines " + std::to_string(first) + "-" + std::to_string(last) + " of " + std::to_string(number) + "]";
    }
    return text;
}

std::string tool_search(const json & args, const std::function<bool()> & cancelled) {
    const auto pattern = text_arg(args, "pattern");
    const auto path = args.contains("path") && args.at("path").is_string() ? args.at("path").get<std::string>() : ".";
    const auto found = run_process({"/usr/bin/grep", "-rnIE", "--exclude-dir=.git", "--exclude-dir=.venv",
            "--exclude-dir=node_modules", "--exclude-dir=build", "--exclude-dir=target", "-e", pattern, "--", path},
            default_timeout_s, cancelled);
    if (found.output.empty()) {
        return found.note.empty() ? "no matches" : found.note;
    }
    std::istringstream lines(found.output);
    std::string line, text;
    int matches = 0;
    while (std::getline(lines, line)) {
        if (++matches <= max_search_matches) {
            text += clip(line.rfind("./", 0) == 0 ? line.substr(2) : line, max_line_bytes) + "\n";
        }
    }
    if (matches > max_search_matches) {
        text += "[" + std::to_string(matches - max_search_matches) + " more matches, use a narrower pattern or path]";
    }
    return clip(text);
}

std::string tool_edit(const json & args) {
    const auto path = text_arg(args, "path");
    const auto before = text_arg(args, "old");
    const auto after = text_arg(args, "new");
    if (before.empty() || before == after) {
        throw tool_error(before.empty() ? "old must not be empty" : "old and new are the same");
    }
    auto text = read_file(path);
    const auto position = text.find(before);
    if (position == std::string::npos) {
        throw tool_error("old was not found in " + path + ". It must match the file exactly, including indentation");
    }
    if (text.find(before, position + 1) != std::string::npos) {
        throw tool_error("old occurs more than once in " + path + ". Add a neighbouring line to make it unique");
    }
    write_file(path, text.replace(position, before.size(), after));
    return "ok";
}

std::string tool_write(const json & args) {
    write_file(text_arg(args, "path"), text_arg(args, "content"));
    return "ok";
}

std::string tool_bash(const json & args, const std::function<bool()> & cancelled) {
    const auto result = run_process({"/bin/bash", "-c", text_arg(args, "command")},
            int_arg(args, "timeout", default_timeout_s), cancelled);
    auto text = clip(result.output);
    if (!result.note.empty()) {
        text += "\n[" + result.note + "]";
    } else if (result.status != 0) {
        text += "\n[exit status " + std::to_string(result.status) + "]";
    }
    return text.empty() ? "[no output]" : text;
}

json tool(const char * name, const char * description, const json & properties, const json & required) {
    return {{"type", "function"}, {"function", {{"name", name}, {"description", description},
            {"parameters", {{"type", "object"}, {"properties", properties}, {"required", required}}}}}};
}
} // namespace

json agent_tool_definitions() {
    const json text = {{"type", "string"}}, number = {{"type", "integer"}};
    return json::array({
        tool("read", "Read a text file, 200 lines unless limit says otherwise.",
                {{"path", text},
                 {"offset", {{"type", "integer"}, {"description", "First line to read, starting at 1. Defaults to 1."}}},
                 {"limit", {{"type", "integer"}, {"description", "Maximum lines to read from offset. Defaults to 200."}}}}, {"path"}),
        tool("search", "Find lines matching an extended regular expression in a file or directory.",
                {{"pattern", text}, {"path", text}}, {"pattern"}),
        tool("edit", "Replace text that occurs exactly once in a file. Keep old short.",
                {{"path", text}, {"old", text}, {"new", text}}, {"path", "old", "new"}),
        tool("write", "Create a file. Use edit to change an existing one.",
                {{"path", text}, {"content", text}}, {"path", "content"}),
        tool("bash", "Run a shell command. It is stopped after timeout seconds, 120 by default.",
                {{"command", text}, {"timeout", number}}, {"command"}),
    });
}

std::string agent_run_tool(const std::string & name, const json & args, const std::function<bool()> & cancelled) {
    try {
        if (name == "read") { return tool_read(args); }
        if (name == "search") { return tool_search(args, cancelled); }
        if (name == "edit") { return tool_edit(args); }
        if (name == "write") { return tool_write(args); }
        if (name == "bash") { return tool_bash(args, cancelled); }
        return "error: unknown tool " + name;
    } catch (const std::exception & e) {
        return std::string("error: ") + e.what();
    }
}
