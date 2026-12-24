#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/hidsystem/IOHIDEventSystemClient.h>
#include <IOKit/hidsystem/IOHIDServiceClient.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

// IOHIDEventSystem's private temperature API. The base M1 SMC has no GPU die
// keys, and its CPU keys read up to 5 C below the PMU die sensors under GPU load.
extern "C" {
typedef struct __IOHIDEvent * IOHIDEventRef;
IOHIDEventSystemClientRef IOHIDEventSystemClientCreate(CFAllocatorRef allocator);
int IOHIDEventSystemClientSetMatching(IOHIDEventSystemClientRef client, CFDictionaryRef matching);
IOHIDEventRef IOHIDServiceClientCopyEvent(IOHIDServiceClientRef service, int64_t type, int32_t options, int64_t timestamp);
double IOHIDEventGetFloatValue(IOHIDEventRef event, int32_t field);
}

class fan_boost_die_sensors {
    static constexpr int64_t temperature_event = 15;
    IOHIDEventSystemClientRef client = nullptr;

    static bool die_sensor(IOHIDServiceClientRef service, char (&name)[32]) {
        const auto product = IOHIDServiceClientCopyProperty(service, CFSTR("Product"));
        name[0] = 0;
        const bool named = product && CFGetTypeID(product) == CFStringGetTypeID() &&
            CFStringGetCString(static_cast<CFStringRef>(product), name, sizeof(name), kCFStringEncodingUTF8);
        if (product) {
            CFRelease(product);
        }
        return named && (std::strncmp(name, "PMU tdie", 8) == 0 || std::strncmp(name, "PMU2 tdie", 9) == 0);
    }

public:
    fan_boost_die_sensors() {
        client = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
        if (!client) {
            return;
        }
        const int page = 0xff00; // Apple vendor usage page
        const int usage = 5;     // temperature sensor
        const void * keys[] = {CFSTR("PrimaryUsagePage"), CFSTR("PrimaryUsage")};
        const void * values[] = {CFNumberCreate(nullptr, kCFNumberIntType, &page), CFNumberCreate(nullptr, kCFNumberIntType, &usage)};
        const auto matching = values[0] && values[1] ? CFDictionaryCreate(nullptr, keys, values, 2,
            &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks) : nullptr;
        if (matching) {
            IOHIDEventSystemClientSetMatching(client, matching);
            CFRelease(matching);
        } else {
            CFRelease(client);
            client = nullptr;
        }
        for (const auto value : values) {
            if (value) {
                CFRelease(value);
            }
        }
    }

    ~fan_boost_die_sensors() {
        if (client) {
            CFRelease(client);
        }
    }

    fan_boost_die_sensors(const fan_boost_die_sensors &) = delete;
    fan_boost_die_sensors & operator=(const fan_boost_die_sensors &) = delete;

    // Requires exactly the expected number of PMU die sensors, each in range
    // and accepted by accept(name, value).
    template<typename Accept>
    std::optional<float> hottest(size_t expected, float coldest, Accept && accept) const {
        const auto services = client ? IOHIDEventSystemClientCopyServices(client) : nullptr;
        if (!services) {
            return std::nullopt;
        }
        size_t count = 0;
        float hottest = 0;
        bool valid = true;
        for (CFIndex i = 0; valid && i < CFArrayGetCount(services); ++i) {
            const auto service = static_cast<IOHIDServiceClientRef>(const_cast<void *>(CFArrayGetValueAtIndex(services, i)));
            char name[32];
            if (!die_sensor(service, name)) {
                continue;
            }
            const auto event = IOHIDServiceClientCopyEvent(service, temperature_event, 0, 0);
            const double value = event ? IOHIDEventGetFloatValue(event, static_cast<int32_t>(temperature_event << 16)) : NAN;
            if (event) {
                CFRelease(event);
            }
            valid = std::isfinite(value) && value >= coldest && value <= 120 && accept(name, static_cast<float>(value));
            hottest = std::max(hottest, static_cast<float>(value));
            ++count;
        }
        CFRelease(services);
        if (!valid || count != expected) {
            return std::nullopt;
        }
        return hottest;
    }
};
