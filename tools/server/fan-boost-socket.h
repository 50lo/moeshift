#pragma once

#include <cstddef>
#include <sys/socket.h>
#include <sys/un.h>

inline constexpr char fan_boost_socket_path[] = "/var/run/lode-fan-boost.sock";

inline sockaddr_un fan_boost_address() {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    for (size_t i = 0; i < sizeof(fan_boost_socket_path); ++i) {
        address.sun_path[i] = fan_boost_socket_path[i];
    }
    return address;
}
