#import <Foundation/Foundation.h>

#include "fan-boost-hid.h"
#include "fan-boost-smc.h"
#include "fan-boost-socket.h"

#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <mach/mach_time.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <string>
#include <sys/sysctl.h>
#include <thread>
#include <time.h>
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
// The heartbeat timeout only catches a worker that hangs with its socket
// open; a crash or exit closes the socket and ends the boost at once. The
// worker beats once per batch, and a 3,072-token prefill batch takes about
// 16 s on the base M1, longer late in a 128K prompt, so 15 s ended boosts in
// the middle of prefill. A hung worker now keeps the boost for up to 60 s.
// The temperature checks continue meanwhile; hold_boost explains why a fixed
// target can still cool less than macOS would.
constexpr auto heartbeat_timeout = 60s;
constexpr auto idle_hold = 30s;
constexpr auto idle_timeout = 4min;
// The main thread reports progress several times a second. If one SMC or HID
// call blocks, every check stops while the fans stay in manual mode, and
// launchd restarts the helper only after it exits. The watchdog thread then
// restores automatic mode, waits this long for the restore, and exits.
constexpr auto stall_limit = 10s;
constexpr auto stall_restore_wait = 7s;
// Sleep waits at most this long for a boost to restore automatic mode.
constexpr auto sleep_restore_wait = 10s;
volatile std::sig_atomic_t stopping = 0;

struct fan_keys {
    const char * mode;
    const char * target;
    const char * actual;
    const char * minimum;
    const char * maximum;
    const char * recovery_marker;
};
constexpr fan_keys fan_table[] = {
    {"F0Md", "F0Tg", "F0Ac", "F0Mn", "F0Mx", "/var/run/lode-fan-boost.fan0"},
    {"F1Md", "F1Tg", "F1Ac", "F1Mn", "F1Mx", "/var/run/lode-fan-boost.fan1"},
};

struct model_profile {
    const char * model;
    size_t fans;                // the first entries of fan_table
    const char (*sensors)[5];   // SMC die temperatures
    size_t sensor_count;
    float coldest_celsius;      // a lower reading means a failed sensor
    size_t die_sensors;         // HID PMU die sensors that must be present, or 0
    std::chrono::seconds stale_after; // a sensor unchanged this long in a boost is stale, or 0s
};
constexpr char macbook_pro_sensors[][5] = {
    "Tp02", "Tp06", "Tp0A", "Tp0E", "Tp0I", "Tp0M", "Tp0Q", "Tp0U", // CPU
    "Tg04", "Tg05", "Tg0C", "Tg0D",                                 // GPU
};
// Base M1 keys that track CPU and GPU load. Its SMC has no GPU die keys, so
// the PMU die sensors are required as well.
constexpr char mac_mini_sensors[][5] = {
    "Tp2x", "Tp3x", "Tp4x", "Tp5x", "Tp7x", "Tp8x", "Tp9x",
    "Tc0x", "Tc7x", "Tc8x", "Tc9x", "Tcax", "Te0x", "Te3x",
};
// Every Mac mini sensor changed at least every 6 s, idle and under GPU load.
// The MacBook Pro sensors have not been measured, so the check is off there.
constexpr model_profile profiles[] = {
    {"MacBookPro18,1", 2, macbook_pro_sensors, std::size(macbook_pro_sensors), 0, 0, 0s},
    {"Macmini9,1", 1, mac_mini_sensors, std::size(mac_mini_sensors), 10, 15, 30s},
};
const model_profile * profile = nullptr; // set once in main before any SMC access

struct {
    const fan_keys * begin() const { return fan_table; }
    const fan_keys * end() const { return fan_table + profile->fans; }
    size_t size() const { return profile->fans; }
    const fan_keys & operator[](size_t i) const { return fan_table[i]; }
} constexpr fans;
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

// This clock stops in sleep, so a wake does not look like a stall.
std::chrono::nanoseconds uptime() {
    return std::chrono::nanoseconds(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
}

std::atomic<std::chrono::nanoseconds::rep> last_progress{0};

void progress() {
    last_progress = uptime().count();
}

// write(2) takes no stdio lock that the stalled thread could hold.
void log_line(const char * text) {
    write(STDERR_FILENO, text, std::strlen(text));
}

// The power thread sets sleep_pending before the system sleeps and clears it
// after wake. boosting is true from the first fan write of a boost until
// automatic mode is verified. Both sides store their own flag before reading
// the other's, so either the boost sees the sleep or the sleep waits for it.
std::atomic<bool> sleep_pending{false};
std::atomic<bool> boosting{false};
io_connect_t power_connection = IO_OBJECT_NULL;

void power_event(void *, io_service_t, natural_t message, void * argument) {
    const auto notification = reinterpret_cast<intptr_t>(argument);
    switch (message) {
        case kIOMessageCanSystemSleep:
            IOAllowPowerChange(power_connection, notification);
            break;
        case kIOMessageSystemWillSleep: {
            // The boost loop sees this within 200 ms and restores automatic
            // mode. A stalled helper is the watchdog's job.
            sleep_pending = true;
            const auto deadline = uptime() + sleep_restore_wait;
            while (boosting && uptime() < deadline) {
                std::this_thread::sleep_for(50ms);
            }
            IOAllowPowerChange(power_connection, notification);
            break;
        }
        case kIOMessageSystemWillNotSleep:
        case kIOMessageSystemHasPoweredOn:
            sleep_pending = false;
            break;
        default:
            break;
    }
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

// Follows each sensor through one boost. A frozen but plausible value would
// pass the range checks, so a sensor whose value has not changed for
// profile->stale_after counts as a missing reading.
class sensor_history {
    struct entry {
        float value;
        std::chrono::nanoseconds changed;
    };
    std::map<std::string, entry> entries;

public:
    bool fresh(const char * name, float value) {
        if (profile->stale_after == 0s) {
            return true;
        }
        const auto now = continuous_time();
        const auto [it, added] = entries.try_emplace(name, entry{value, now});
        if (!added && it->second.value != value) {
            it->second = {value, now};
        }
        if (now - it->second.changed < profile->stale_after) {
            return true;
        }
        std::fprintf(stderr, "fan boost: sensor %s unchanged for %lld s\n", name,
            static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(now - it->second.changed).count()));
        return false;
    }
};

std::optional<float> hottest_temperature(const fan_boost_smc & smc, sensor_history * history = nullptr) {
    const auto accept = [history](const char * name, float value) {
        return !history || history->fresh(name, value);
    };
    auto hottest = smc.hottest(profile->sensors, profile->sensor_count, profile->coldest_celsius, accept);
    if (hottest && profile->die_sensors) {
        static const fan_boost_die_sensors die;
        const auto value = die.hottest(profile->die_sensors, profile->coldest_celsius, accept);
        hottest = value ? std::optional<float>(std::max(*hottest, *value)) : std::nullopt;
    }
    return hottest;
}

std::optional<float> temperature_with_headroom(const fan_boost_smc & smc, sensor_history * history = nullptr) {
    const auto hottest = hottest_temperature(smc, history);
    if (!hottest || *hottest >= handoff_celsius ||
            NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious) {
        return std::nullopt;
    }
    return hottest;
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
    const auto hottest = hottest_temperature(smc);
    if (!hottest) {
        std::fputs("fan boost: could not read every temperature sensor\n", stderr);
        return 1;
    }
    std::printf("Hottest sensor: %.1f C\n", *hottest);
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
        progress();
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

// Writes automatic mode to the selected fans until three reads in a row
// confirm it, at most 20 checks 250 ms apart. An immediate automatic read may
// still precede a pending manual change, so the write goes out even if the
// first read would be automatic, and again for any fan that still reads
// manual.
template<typename Attempt>
bool settle_automatic(const fan_boost_smc & smc, const bool * selected, Attempt && attempt_started) {
    for (size_t i = 0; i < std::size(fans); ++i) {
        if (selected[i]) {
            smc.write_mode(fans[i].mode, 0);
        }
    }
    int stable_reads = 0;
    for (int attempt = 0; attempt < 20; ++attempt) {
        attempt_started();
        std::this_thread::sleep_for(250ms);
        bool restored = true;
        for (size_t i = 0; i < std::size(fans); ++i) {
            if (selected[i] && !automatic_mode(smc.byte(fans[i].mode))) {
                smc.write_mode(fans[i].mode, 0);
                restored = false;
            }
        }
        stable_reads = restored ? stable_reads + 1 : 0;
        if (stable_reads >= 3) {
            return true;
        }
    }
    return false;
}

bool restore_automatic(const fan_boost_smc & smc, const char * reason) {
    bool pending[std::size(fan_table)]{};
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
    if (settle_automatic(smc, pending, progress)) {
        for (size_t i = 0; i < std::size(fans); ++i) {
            if (pending[i] && unlink(fans[i].recovery_marker) != 0) {
                std::perror(fans[i].recovery_marker);
                return false;
            }
        }
        std::fprintf(stderr, "fan boost ended (%s): automatic mode verified\n", reason);
        return true;
    }
    std::fputs("fan boost: automatic mode could not be verified; check the fans and restart macOS\n", stderr);
    return false;
}

// Set once the helper holds the lock and profile is known. Before that the
// helper has touched no fan and may not own them.
std::atomic<bool> owns_fans{false};

// Runs on its own thread from before the first SMC call, so a restarted
// helper that hangs on startup exits and launchd tries again. After a stall
// in a helper that owns the fans, it opens its own SMC connection, restores
// and verifies automatic mode on every fan, then exits. In a test on the Mac
// mini a single mode write left the fan in manual mode; the verified restore
// did not. The recovery markers stay, so the helper that launchd restarts
// verifies automatic mode again. The helper exits even if the restore never
// returns.
[[noreturn]] void watch_progress() {
    for (;;) {
        std::this_thread::sleep_for(1s);
        if (uptime() - std::chrono::nanoseconds(last_progress) < stall_limit) {
            continue;
        }
        if (!owns_fans) {
            log_line("fan boost: helper stalled during startup; exiting\n");
            _exit(EXIT_FAILURE);
        }
        log_line("fan boost: helper stalled; restoring automatic mode and exiting\n");
        static std::atomic<int> outcome{0}; // 1 verified, 2 not verified
        std::thread([] {
            static const fan_boost_smc smc;
            bool every_fan[std::size(fan_table)]{};
            std::fill(every_fan, every_fan + std::size(fans), true);
            outcome = settle_automatic(smc, every_fan, [] {}) ? 1 : 2;
        }).detach();
        const auto deadline = uptime() + stall_restore_wait;
        while (outcome == 0 && uptime() < deadline) {
            std::this_thread::sleep_for(50ms);
        }
        log_line(outcome == 1 ? "fan boost: automatic mode verified after the stall\n" :
            outcome == 2 ? "fan boost: automatic mode could not be verified after the stall\n" :
            "fan boost: the automatic mode restore did not finish\n");
        _exit(EXIT_FAILURE);
    }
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
        progress();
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
        progress();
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

// A boost has no time limit. The worker asks only once per stretch of
// inference, so a five-minute limit left the rest of a long prompt (a 128K
// prompt takes about 13 minutes on the base M1) at the automatic speed.
// Every check below stays in force for the whole boost.
//
// While a boost holds a fan in manual mode, macOS cannot raise it. As the chip
// heats up, automatic mode can ask for more than the fixed 2,500 or 3,200 RPM
// target (an M1 Pro reached 4,306 and 4,767 RPM in automatic mode), so a boost
// can cool less than macOS would. The 85 C handoff bounds that, and the
// watchdog covers a helper that stops running these checks.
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
    sensor_history history;
    while (!stopping) {
        progress();
        if (sleep_pending) {
            return "system sleep";
        }
        const auto event = read_worker_event(peer, 200);
        const auto now = continuous_time();
        if (stopping) {
            break;
        }
        if (event == worker_event::disconnected) {
            return "worker disconnected";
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
            const auto temperature = temperature_with_headroom(smc, &history);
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
                float actual[std::size(fan_table)]{};
                for (size_t i = 0; i < std::size(fans); ++i) {
                    const auto value = smc.number(fans[i].actual);
                    if (!value || *value < rpm - 350) {
                        return "fan speed did not rise";
                    }
                    actual[i] = *value;
                }
                if (!verified) {
                    std::fputs("fan boost verified at", stderr);
                    for (size_t i = 0; i < std::size(fans); ++i) {
                        std::fprintf(stderr, "%s %.0f", i ? " and" : "", actual[i]);
                    }
                    std::fputs(" RPM\n", stderr);
                }
                verified = true;
            }
            next_check = now + 1s;
        }
    }
    return "helper stopping";
}

bool serve(const fan_boost_smc & smc, int peer) {
    progress();
    if (read_worker_event(peer, 500) != worker_event::active || stopping || !can_boost(smc)) {
        std::fputs("fan boost skipped: no request, unsafe temperature, or unexpected fan state\n", stderr);
        return true;
    }
    boosting = true;
    if (sleep_pending) {
        boosting = false;
        std::fputs("fan boost skipped: the system is going to sleep\n", stderr);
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
    const bool restored = restore_automatic(smc, reason);
    boosting = false;
    return restored;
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
        if (!status) {
            progress();
            std::thread(watch_progress).detach();
        }
        char model[32]{};
        size_t size = sizeof(model);
        fan_boost_smc smc;
        if (sysctlbyname("hw.model", model, &size, nullptr, 0) == 0) {
            for (const auto & candidate : profiles) {
                if (std::strcmp(model, candidate.model) == 0) {
                    profile = &candidate;
                }
            }
        }
        if (!profile || smc.byte("FNum") != profile->fans || !smc.diagnostic_key_absent()) {
            std::fputs("fan boost supports the MacBookPro18,1 and Macmini9,1 direct fan controls only\n", stderr);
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
        owns_fans = true;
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
                    std::fputs("fan boost: could not verify every fan in automatic mode\n", stderr);
                    return 1;
                }
            }
            std::puts("All fans in automatic mode.");
            return 0;
        }
        IONotificationPortRef power_port = nullptr;
        io_object_t power_notifier = IO_OBJECT_NULL;
        power_connection = IORegisterForSystemPower(nullptr, &power_port, power_event, &power_notifier);
        if (!power_connection) {
            std::fputs("fan boost: could not register for sleep notifications\n", stderr);
            return 1;
        }
        std::thread([power_port] {
            CFRunLoopAddSource(CFRunLoopGetCurrent(), IONotificationPortGetRunLoopSource(power_port), kCFRunLoopDefaultMode);
            CFRunLoopRun();
        }).detach();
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
                progress();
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
