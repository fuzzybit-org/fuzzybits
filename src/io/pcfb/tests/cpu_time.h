#pragma once

// The process's CPU time in seconds: the user and system time of all its threads.
//
// The scale tests bound how long their single-threaded code takes. Wall time grows when the host is busy, for
// example while the rest of the suite runs beside a test, although the code does the same work; CPU time counts
// only the time the process runs. std::clock() would not do: on Windows it measures wall time.

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

#include <stdexcept>

namespace fuzzybits_test {

[[nodiscard]] inline double process_cpu_seconds() {
#if defined(_WIN32)
    FILETIME creation{};
    FILETIME exit{};
    FILETIME kernel{};
    FILETIME user{};
    if (GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user) == 0) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    const auto ticks = [](const FILETIME &time) { return (static_cast<unsigned long long>(time.dwHighDateTime) << 32U) | time.dwLowDateTime; };
    return static_cast<double>(ticks(kernel) + ticks(user)) * 1.0e-7; // FILETIME counts 100 ns
#else
    timespec now{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now) != 0) {
        throw std::runtime_error("clock_gettime(CLOCK_PROCESS_CPUTIME_ID) failed");
    }
    return static_cast<double>(now.tv_sec) + static_cast<double>(now.tv_nsec) * 1.0e-9;
#endif
}

} // namespace fuzzybits_test
