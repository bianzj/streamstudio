#pragma once

#include <cstdlib>
#include <cstring>
#include <string>

namespace stream_engine {

inline const char* environment(const char* name)
{
    if (const char* value = std::getenv(name)) return value;
    constexpr char prefix[] = "STREAM_ENGINE_";
    constexpr auto prefixLength = sizeof(prefix) - 1;
    if (std::strncmp(name, prefix, prefixLength) != 0) return nullptr;
    const std::string previous = std::string("HISTREAM_") + (name + prefixLength);
    return std::getenv(previous.c_str());
}

}  // namespace stream_engine
