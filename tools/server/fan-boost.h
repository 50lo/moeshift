#pragma once

#include "fan-boost-socket.h"

#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

// Used only on the inference thread. Report idle without closing the socket so
// the helper can distinguish an idle worker from a worker that exited.
class fan_boost {
    using clock = std::chrono::steady_clock;
    clock::time_point started{};
    clock::time_point next_heartbeat{};
    int fd = -1;
    bool attempted = false;
    bool warned = false;

    void disconnect() {
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

public:
    ~fan_boost() { disconnect(); }

    void update(bool active) {
        if (!active) {
            if (fd >= 0 && started != clock::time_point{} && send(fd, "I", 1, 0) != 1) {
                disconnect();
            }
            started = {};
            attempted = false;
            return;
        }
        const auto now = clock::now();
        if (started == clock::time_point{}) {
            started = now;
            next_heartbeat = now;
        }
        if (fd < 0 && !attempted && now - started >= std::chrono::seconds(2)) {
            attempted = true;
            const auto address = fan_boost_address();
            const int no_sigpipe = 1;
            fd = socket(AF_UNIX, SOCK_STREAM, 0);
            if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 || fcntl(fd, F_SETFL, O_NONBLOCK) < 0 ||
                    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe)) < 0 ||
                    connect(fd, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) < 0) {
                disconnect();
                if (!warned) {
                    std::fputs("lode-server: fan boost helper unavailable\n", stderr);
                    warned = true;
                }
            }
        }
        if (fd >= 0 && now >= next_heartbeat) {
            if (send(fd, "B", 1, 0) != 1) {
                disconnect();
            }
            next_heartbeat = now + std::chrono::seconds(1);
        }
    }
};
