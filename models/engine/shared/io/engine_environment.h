// 原生引擎环境变量入口，统一处理产品改名前的 HISTREAM_ 兼容键。

#pragma once

#include <cstdlib>
#include <cstring>
#include <string>

namespace stream_engine {

// 优先使用原名；仅当 STREAM_ENGINE_ 键不存在时尝试对应的 HISTREAM_ 键。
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
