#pragma once
// Minimal native adapter: upstream AStar needs only elapsed wall-clock time.
#include <chrono>
#include <cstdio>
#include <memory>
#include <algorithm>
namespace ros {
struct Duration { double seconds; double toSec() const { return seconds; } };
struct Time {
    double seconds;
    static Time now() { return {std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()}; }
    Duration operator-(Time other) const { return {seconds-other.seconds}; }
};
}
#define ROS_ERROR(...) do { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); } while (0)
#define ROS_WARN(...) ROS_ERROR(__VA_ARGS__)
