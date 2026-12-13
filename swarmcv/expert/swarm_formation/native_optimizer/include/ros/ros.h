#pragma once
#include <cstdio>
#include <memory>
#include <algorithm>
#include <string>
#include <map>
namespace ros {
struct Duration { double seconds=0; double toSec() const { return seconds; } };
// All peer curves start at zero in a frozen planning snapshot.
struct Time { double seconds=0; static Time now() { return {}; }
 double toSec() const {return seconds;} Duration operator-(Time t) const {return {seconds-t.seconds};} };
struct NodeHandle {
 std::map<std::string,double> values;
 template<class T> void param(const std::string& k,T& out,T fallback) {
  auto i=values.find(k); out=i==values.end()?fallback:static_cast<T>(i->second);
 }
};
}
#define ROS_ERROR(...) do { std::fprintf(stderr,__VA_ARGS__); std::fputc('\n',stderr); } while(0)
#define ROS_WARN(...) ROS_ERROR(__VA_ARGS__)
