// 原生引擎线程参数：区分无效输入与超出硬件并发度的有效请求。

#pragma once

#include <algorithm>
#include <charconv>
#include <optional>
#include <string_view>
#include <thread>

namespace stream_engine {

// 只接受完整的正整数字符串；空串、溢出或尾随字符均返回空值。
inline std::optional<int> parseThreadCount(std::string_view value)
{
    if (value.empty()) return std::nullopt;
    int count = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, count);
    if (parsed.ec != std::errc{} || parsed.ptr != end || count < 1) return std::nullopt;
    return count;
}

// 将请求限制到可用并发度内；硬件并发度未知时使用一个线程。
inline int boundThreadCount(int requested, unsigned processors = std::thread::hardware_concurrency())
{
    const auto count = static_cast<unsigned>((std::max)(1, requested));
    return static_cast<int>((std::min)(count, (std::max)(1U, processors)));
}

} // namespace stream_engine
