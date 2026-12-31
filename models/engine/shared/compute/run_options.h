// 共享命令行选项解析；未显式指定后端时由上层选择计算路径。

#pragma once

#include "native_threads.h"

#include <stdexcept>
#include <string>

namespace stream_engine {

enum class Backend { Cpu, Gpu, Auto, VulkanCpu };

struct RunOptions {
    std::optional<Backend> backend;
    int threads = 0;
};

// 严格匹配四种后端名称；vk-cpu 与原生 cpu 是不同执行路径。
inline Backend parseBackend(std::string_view value)
{
    if (value == "cpu") return Backend::Cpu;
    if (value == "gpu") return Backend::Gpu;
    if (value == "auto") return Backend::Auto;
    if (value == "vk-cpu") return Backend::VulkanCpu;
    throw std::invalid_argument("--backend requires cpu, gpu, auto or vk-cpu");
}

// 合并旧版后端开关与新选项，拒绝重复指定、缺值和未知参数。
template<class Iterator>
RunOptions parseRunOptions(Iterator first, Iterator last, std::string_view legacyFlag, Backend legacyBackend)
{
    RunOptions options;
    for (; first != last; ++first) {
        const std::string_view option = *first;
        if (option == "--backend" || (!legacyFlag.empty() && option == legacyFlag)) {
            if (options.backend) throw std::invalid_argument("Select the backend only once");
            if (option == legacyFlag) {
                options.backend = legacyBackend;
            } else {
                if (++first == last) throw std::invalid_argument("--backend requires a value");
                options.backend = parseBackend(*first);
            }
        } else if (option == "--threads") {
            if (options.threads) throw std::invalid_argument("--threads may be given only once");
            const auto count = ++first == last ? std::nullopt : parseThreadCount(*first);
            if (!count) throw std::invalid_argument("--threads requires a positive integer");
            options.threads = *count;
        } else {
            throw std::invalid_argument("Unknown run option: " + std::string(option));
        }
    }
    return options;
}

} // namespace stream_engine
