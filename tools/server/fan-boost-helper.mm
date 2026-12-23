#import <Foundation/Foundation.h>

#include "fan-boost-smc.h"
#include "fan-boost-socket.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <mach/mach_time.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace std::chrono_literals;

constexpr float initial_rpm = 2500;
constexpr int initial_target_resends = 3;
constexpr float high_rpm = 3200;
constexpr float step_up_celsius = 75;
constexpr float handoff_celsius = 85;
constexpr auto step_up_delay = 5s;
constexpr auto initial_spin_up_timeout = 20s;
constexpr auto spin_up_timeout = 10s;
constexpr auto heartbeat_timeout = 15s;
constexpr auto idle_hold = 30s;
constexpr auto maximum_boost = 5min;
constexpr auto idle_timeout = 4min;
volatile std::sig_atomic_t stopping = 0;

struct fan_keys {
    const char * mode;
    const char * target;
    const char * actual;
    const char * minimum;
    const char * maximum;
    const char * recovery_marker;
};
constexpr fan_keys fans[] = {
    {"F0Md", "F0Tg", "F0Ac", "F0Mn", "F0Mx", "/var/run/lode-fan-boost.fan0"},
    {"F1Md", "F1Tg", "F1Ac", "F1Mn", "F1Mx", "/var/run/lode-fan-boost.fan1"},
};
constexpr char lock_path[] = "/var/run/lode-fan-boost.lock";

// This clock advances in sleep, so a queued heartbeat cannot revive a lease
// that expired while the machine was asleep.
std::chrono::nanoseconds continuous_time() {
    static const mach_timebase_info_data_t timebase = [] {
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        return info;
    }();
    const auto ticks = mach_continuous_time();
    return std::chrono::nanoseconds(ticks * timebase.numer / timebase.denom);
}

void stop(int) {
    stopping = 1;
}

bool install_stop_handlers() {
    struct sigaction action{};
    action.sa_handler = stop;
    sigemptyset(&action.sa_mask);
    sigset_t signals;
    sigemptyset(&signals);
    for (int signal : {SIGINT, SIGTERM, SIGHUP}) {
        if (sigaction(signal, &action, nullptr) != 0 || sigaddset(&signals, signal) != 0) {
            return false;
        }
    }
    return sigprocmask(SIG_UNBLOCK, &signals, nullptr) == 0;
}

std::optional<float> temperature_with_headroom(const fan_boost_smc & smc) {
    const auto cpu = smc.hottest(fan_boost_cpu_sensors);
    const auto gpu = smc.hottest(fan_boost_gpu_sensors);
    if (!cpu || !gpu || *cpu >= handoff_celsius || *gpu >= handoff_celsius ||
            NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious) {
        return std::nullopt;
    }
    return std::max(*cpu, *gpu);
}

bool automatic_mode(std::optional<uint8_t> mode) {
    return mode == 0 || mode == 3;
}

int print_fan_status(const fan_boost_smc & smc) {
    for (size_t i = 0; i < std::size(fans); ++i) {
        const auto mode = smc.byte(fans[i].mode);
        const auto actual = smc.number(fans[i].actual);
        if (!mode || !actual) {
            std::fputs("fan boost: could not read fan state\n", stderr);
            return 1;
        }
        std::printf("Fan %zu: %s (SMC mode %u), %.0f RPM\n", i,
            automatic_mode(mode) ? "automatic" : *mode == 1 ? "manual" : "unknown",
            static_cast<unsigned>(*mode), *actual);
    }
    return 0;
}

bool root_only_file(const struct stat & info) {
    return S_ISREG(info.st_mode) && info.st_uid == 0 && (info.st_mode & 0077) == 0;
}

bool take_helper_lock(int fd, bool wait_for_exit) {
    const auto deadline = continuous_time() + 20s;
    do {
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
            return true;
        }
        if (!wait_for_exit || errno != EWOULDBLOCK) {
            return false;
        }
        std::this_thread::sleep_for(100ms);
    } while (!stopping && continuous_time() < deadline);
    return false;
}

bool mark_for_recovery(const fan_keys & fan) {
    // The marker must exist before issuing any SMC write. Its presence is
    // enough to recover after process death, even between the two fan writes.
    const int fd = open(fan.recovery_marker, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        std::perror(fan.recovery_marker);
        return false;
    }
    close(fd);
    return true;
}

bool restore_automatic(const fan_boost_smc & smc, const char * reason) {
    bool pending[std::size(fans)]{};
    bool any_pending = false;
    for (size_t i = 0; i < std::size(fans); ++i) {
        struct stat info{};
        if (lstat(fans[i].recovery_marker, &info) == 0) {
            if (!root_only_file(info)) {
                std::fprintf(stderr, "fan boost: invalid recovery marker %s\n", fans[i].recovery_marker);
                return false;
            }
            any_pending = pending[i] = true;
        } else if (errno != ENOENT) {
            std::perror(fans[i].recovery_marker);
            return false;
        }
    }
    if (!any_pending) {
        return true;
    }
    // An immediate automatic read may still precede a pending manual change.
    // Send the automatic command even if the first read would be automatic.
    for (size_t i = 0; i < std::size(fans); ++i) {
        if (pending[i]) {
            smc.write_mode(fans[i].mode, 0);
        }
    }
    int stable_reads = 0;
    for (int attempt = 0; attempt < 20; ++attempt) {
        std::this_thread::sleep_for(250ms);
        bool restored = true;
        for (size_t i = 0; i < std::size(fans); ++i) {
            if (pending[i] && !automatic_mode(smc.byte(fans[i].mode))) {
                smc.write_mode(fans[i].mode, 0);
                restored = false;
            }
        }
        stable_reads = restored ? stable_reads + 1 : 0;
        if (stable_reads >= 3) {
            for (size_t i = 0; i < std::size(fans); ++i) {
                if (pending[i] && unlink(fans[i].recovery_marker) != 0) {
                    std::perror(fans[i].recovery_marker);
                    return false;
                }
            }
            std::fprintf(stderr, "fan boost ended (%s): automatic mode verified\n", reason);
            return true;
        }
    }
    std::fputs("fan boost: automatic mode could not be verified; check the fans and restart macOS\n", stderr);
    return false;
}

bool remove_stale_socket(const sockaddr_un & address) {
    struct stat info{};
    if (lstat(fan_boost_socket_path, &info) != 0) {
        return errno == ENOENT;
    }
    if (!S_ISSOCK(info.st_mode)) {
        return false;
    }
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    const bool stale = fcntl(fd, F_SETFL, O_NONBLOCK) == 0 &&
        connect(fd, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) == -1 && errno == ECONNREFUSED;
    close(fd);
    return stale && unlink(fan_boost_socket_path) == 0;
}

bool can_boost(const fan_boost_smc & smc) {
    if (!temperature_with_headroom(smc)) {
        return false;
    }
    for (const auto & fan : fans) {
        const auto current = smc.number(fan.actual);
        const auto target = smc.number(fan.target);
        const auto min = smc.number(fan.minimum);
        const auto max = smc.number(fan.maximum);
        if (!automatic_mode(smc.byte(fan.mode)) || !current || !target || !min || !max ||
                *current < 0 || *current >= initial_rpm || *target < 0 || *target >= initial_rpm ||
                *min <= 0 || *min > initial_rpm || *max < high_rpm) {
            return false;
        }
    }
    return true;
}

bool set_target(const fan_boost_smc & smc, const fan_keys & fan, float rpm) {
    smc.write_target(fan.target, rpm);
    const auto deadline = continuous_time() + 500ms;
    do {
        if (smc.number(fan.target) == rpm && smc.byte(fan.mode) == 1) {
            return true;
        }
        std::this_thread::sleep_for(10ms);
    } while (!stopping && continuous_time() < deadline);
    return false;
}

bool set_boost(const fan_boost_smc & smc, const fan_keys & fan) {
    if (!smc.write_mode(fan.mode, 1)) {
        return false;
    }
    // Acknowledgement can precede the new mode appearing in readback. Queue
    // the target as soon as manual mode is visible.
    const auto deadline = continuous_time() + 500ms;
    do {
        if (smc.byte(fan.mode) == 1) {
            return set_target(smc, fan, initial_rpm);
        }
        std::this_thread::sleep_for(10ms);
    } while (!stopping && continuous_time() < deadline);
    return false;
}

enum class worker_event { none, active, idle, disconnected };

worker_event read_worker_event(int peer, int wait_ms) {
    pollfd watch{peer, POLLIN, 0};
    const int ready = poll(&watch, 1, wait_ms);
    if (ready == 0 || (ready < 0 && errno == EINTR)) {
        return worker_event::none;
    }
    if (ready < 0 || (watch.revents & (POLLHUP | POLLERR | POLLNVAL))) {
        return worker_event::disconnected;
    }
    char data[64];
    const auto n = recv(peer, data, sizeof(data), MSG_DONTWAIT);
    if (n <= 0 || !std::all_of(data, data + n, [](char c) { return c == 'B' || c == 'I'; })) {
        return worker_event::disconnected;
    }
    return data[n - 1] == 'B' ? worker_event::active : worker_event::idle;
}

const char * hold_boost(const fan_boost_smc & smc, int peer) {
    const auto started = continuous_time();
    auto deadline = started + heartbeat_timeout;
    auto next_check = started;
    auto target_since = started;
    std::chrono::nanoseconds hot_since{};
    int remaining_resends = initial_target_resends;
    float rpm = initial_rpm;
    bool idle = false;
    bool verified = false;
    while (!stopping) {
        const auto event = read_worker_event(peer, 200);
        const auto now = continuous_time();
        if (stopping) {
            break;
        }
        if (event == worker_event::disconnected) {
            return "worker disconnected";
        }
        if (now - started >= maximum_boost) {
            return "time limit";
        }
        if (now >= deadline) {
            return idle ? "idle hold expired" : "heartbeat expired";
        }
        if (event == worker_event::active) {
            idle = false;
            deadline = now + heartbeat_timeout;
        } else if (event == worker_event::idle && !idle) {
            idle = true;
            hot_since = {};
            deadline = now + idle_hold;
            remaining_resends = 0;
        }
        if (now >= next_check) {
            const auto temperature = temperature_with_headroom(smc);
            if (!temperature) {
                return "thermal handoff";
            }
            for (const auto & fan : fans) {
                if (smc.byte(fan.mode) != 1 || smc.number(fan.target) != rpm) {
                    return "fan control changed";
                }
            }
            // A confirmed target can precede actual spin-up by several seconds.
            // Reassert the initial target a few times as a precaution for slow
            // starts. Our A/B pair did not reproduce the slow start or show a gain.
            if (rpm == initial_rpm && remaining_resends > 0 &&
                    now - started >= std::chrono::seconds(initial_target_resends - remaining_resends + 1)) {
                for (const auto & fan : fans) {
                    smc.write_target(fan.target, initial_rpm);
                }
                --remaining_resends;
            }
            if (!idle && rpm == initial_rpm && *temperature >= step_up_celsius) {
                if (hot_since == std::chrono::nanoseconds{}) {
                    hot_since = now;
                } else if (now - hot_since >= step_up_delay) {
                    for (const auto & fan : fans) {
                        if (!set_target(smc, fan, high_rpm)) {
                            return "higher fan target write or readback failed";
                        }
                    }
                    rpm = high_rpm;
                    target_since = continuous_time();
                    verified = false;
                    std::fprintf(stderr, "fan boost stepped up to %.0f RPM at %.1f C\n", rpm, *temperature);
                }
            } else {
                hot_since = {};
            }
            // The lower target can take longer to start a stationary fan.
            // A thermal step-up starts a fresh spin-up window at the new target.
            const auto spin_up = rpm == initial_rpm ? initial_spin_up_timeout : spin_up_timeout;
            if (now - target_since >= spin_up) {
                const auto left = smc.number(fans[0].actual);
                const auto right = smc.number(fans[1].actual);
                if (!left || !right || *left < rpm - 350 || *right < rpm - 350) {
                    return "fan speed did not rise";
                }
                if (!verified) {
                    std::fprintf(stderr, "fan boost verified at %.0f and %.0f RPM\n", *left, *right);
                }
                verified = true;
            }
            next_check = now + 1s;
        }
    }
    return "helper stopping";
}

bool serve(const fan_boost_smc & smc, int peer) {
    if (read_worker_event(peer, 500) != worker_event::active || stopping || !can_boost(smc)) {
        std::fputs("fan boost skipped: no request, unsafe temperature, or unexpected fan state\n", stderr);
        return true;
    }
    const char * reason = "fan write or readback failed";
    size_t i = 0;
    for (; i < std::size(fans); ++i) {
        const auto & fan = fans[i];
        if (!mark_for_recovery(fan)) {
            reason = "could not record recovery state";
            break;
        }
        if (!set_boost(smc, fan) || stopping) {
            break;
        }
    }
    if (i == std::size(fans)) {
        std::fprintf(stderr, "fan boost active: %.0f RPM\n", initial_rpm);
        reason = hold_boost(smc, peer);
    }
    return restore_automatic(smc, reason);
}
} // namespace

int main(int argc, char ** argv) {
    @autoreleasepool {
        const bool status = argc == 2 && std::strcmp(argv[1], "--status") == 0;
        const bool restore = argc == 2 && std::strcmp(argv[1], "--restore") == 0;
        const bool managed = argc == 3 && std::strcmp(argv[1], "--launchd") == 0;
        char * end = nullptr;
        const auto uid = managed || (argc == 2 && !status && !restore) ? std::strtoul(argv[argc - 1], &end, 10) : 0;
        if ((!status && geteuid() != 0) ||
                (!status && !restore && (uid == 0 || uid >= std::numeric_limits<uid_t>::max() || *end))) {
            std::fputs("usage: lode-fan-helper --status | sudo lode-fan-helper [--launchd] <local user UID> | --restore\n", stderr);
            return 1;
        }
        char model[32]{};
        size_t size = sizeof(model);
        fan_boost_smc smc;
        if (sysctlbyname("hw.model", model, &size, nullptr, 0) != 0 || std::strcmp(model, "MacBookPro18,1") ||
                smc.byte("FNum") != std::size(fans) || !smc.diagnostic_key_absent()) {
            std::fputs("fan boost supports the MacBookPro18,1 direct fan controls only\n", stderr);
            return 1;
        }
        if (status) {
            return print_fan_status(smc);
        }

        if (!install_stop_handlers()) {
            std::perror("fan boost signal setup");
            return 1;
        }
        umask(0177);

        // Keep this file and lock for the lifetime of the process. Removing it
        // would let a second helper lock another inode and take over the fans.
        const int lock = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        struct stat lock_info{};
        // launchctl bootout can return while the helper is still restoring
        // fans. The uninstall verifier waits for that process to exit.
        if (lock < 0 || fstat(lock, &lock_info) != 0 || !root_only_file(lock_info) || !take_helper_lock(lock, restore)) {
            std::fputs("fan boost: another helper is running or the helper lock is unavailable\n", stderr);
            return 1;
        }
        const auto address = fan_boost_address();
        if (stopping || !remove_stale_socket(address)) {
            std::fputs("fan boost: could not claim the fan socket\n", stderr);
            return 1;
        }
        if (!restore_automatic(smc, restore ? "uninstall" : "helper restart") || stopping) {
            return 1;
        }
        if (restore) {
            for (const auto & fan : fans) {
                if (!automatic_mode(smc.byte(fan.mode))) {
                    std::fputs("fan boost: could not verify both fans in automatic mode\n", stderr);
                    return 1;
                }
            }
            std::puts("Both fans in automatic mode.");
            return 0;
        }
        const int listener = socket(AF_UNIX, SOCK_STREAM, 0);
        if (listener < 0 || fcntl(listener, F_SETFL, O_NONBLOCK) != 0 ||
                bind(listener, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0) {
            std::perror("fan boost socket listen setup");
            return 1;
        }
        int result = 0;
        if (chown(fan_boost_socket_path, static_cast<uid_t>(uid), static_cast<gid_t>(-1)) != 0 || listen(listener, 1) != 0) {
            std::perror("fan boost socket setup");
            result = 1;
        } else {
            std::fputs("fan boost helper ready\n", stderr);
            auto idle_since = continuous_time();
            while (!stopping && (managed || continuous_time() - idle_since < idle_timeout)) {
                pollfd watch{listener, POLLIN, 0};
                if (poll(&watch, 1, 1000) <= 0 || !(watch.revents & POLLIN)) {
                    continue;
                }
                const int peer = accept(listener, nullptr, nullptr);
                if (peer < 0) {
                    continue;
                }
                uid_t peer_uid;
                gid_t peer_gid;
                if (getpeereid(peer, &peer_uid, &peer_gid) == 0 && peer_uid == uid) {
                    @autoreleasepool {
                        result = serve(smc, peer) ? 0 : 1;
                    }
                    idle_since = continuous_time();
                }
                close(peer);
                if (result) {
                    break;
                }
            }
        }
        close(listener);
        unlink(fan_boost_socket_path);
        return result;
    }
}
