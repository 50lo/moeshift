#pragma once

#include <IOKit/IOKitLib.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

// AppleSMC's private Apple Silicon user-client ABI. Keep the transport local
// to the helper and identify the expected type and size before accessing a key.
class fan_boost_smc {
    struct message {
        uint32_t key;
        uint8_t reserved[24];
        uint32_t size;
        uint32_t type;
        uint8_t attributes;
        uint8_t padding[3];
        uint8_t result;
        uint8_t status;
        uint8_t command;
        uint8_t padding2;
        uint32_t index;
        uint8_t bytes[32];
    };

    static_assert(sizeof(message) == 80 && offsetof(message, bytes) == 48);

    io_connect_t connection = IO_OBJECT_NULL;

    static uint32_t code(const char * key) {
        uint32_t value = 0;
        for (size_t i = 0; i < 4; ++i) {
            value = (value << 8) | static_cast<uint8_t>(key[i]);
        }
        return value;
    }

    bool call(const message & request, message & reply) const {
        if (!connection) {
            return false;
        }
        size_t size = sizeof(reply);
        return IOConnectCallStructMethod(connection, 2, &request, sizeof(request), &reply, &size) == KERN_SUCCESS &&
            size == sizeof(reply);
    }

    template<typename T>
    bool transfer(const char * key, const char * type, T & value, bool write) const {
        message request{};
        request.key = code(key);
        request.command = 9; // key info
        message reply{};
        const uint8_t access = write ? 0x40 : 0x80;
        if (!call(request, reply) || reply.result || reply.size != sizeof(value) ||
                reply.type != code(type) || !(reply.attributes & access)) {
            return false;
        }
        request.size = sizeof(value);
        request.command = write ? 6 : 5;
        if (write) {
            std::memcpy(request.bytes, &value, sizeof(value));
        }
        if (!call(request, reply) || reply.result) {
            return false;
        }
        if (!write) {
            std::memcpy(&value, reply.bytes, sizeof(value));
        }
        return true;
    }

public:
    fan_boost_smc() {
        const auto service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
        if (service) {
            IOServiceOpen(service, mach_task_self(), 0, &connection);
            IOObjectRelease(service);
        }
    }

    ~fan_boost_smc() {
        if (connection) {
            IOServiceClose(connection);
        }
    }

    fan_boost_smc(const fan_boost_smc &) = delete;
    fan_boost_smc & operator=(const fan_boost_smc &) = delete;

    bool diagnostic_key_absent() const {
        message request{};
        request.key = code("Ftst");
        request.command = 9;
        message reply{};
        return call(request, reply) && reply.result == 0x84;
    }

    std::optional<uint8_t> byte(const char * key) const {
        uint8_t value;
        if (transfer(key, "ui8 ", value, false)) {
            return value;
        }
        return std::nullopt;
    }

    std::optional<float> number(const char * key) const {
        float value;
        if (transfer(key, "flt ", value, false) && std::isfinite(value)) {
            return value;
        }
        return std::nullopt;
    }

    bool write_mode(const char * key, uint8_t value) const { return transfer(key, "ui8 ", value, true); }
    bool write_target(const char * key, float value) const { return transfer(key, "flt ", value, true); }

    // A reading below coldest or above 120 C means a failed sensor, and so
    // does one that accept(key, value) rejects.
    template<typename Accept>
    std::optional<float> hottest(const char (*keys)[5], size_t count, float coldest, Accept && accept) const {
        float hottest = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto value = number(keys[i]);
            if (!value || *value < coldest || *value > 120 || !accept(keys[i], *value)) {
                return std::nullopt;
            }
            hottest = std::max(hottest, *value);
        }
        return hottest;
    }
};
