// 面元后端选择与可重试计算段：区分设备故障回退和必须上报的核对失败。

#pragma once

#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace histream::facet {

enum class Backend { Cpu, Gpu, Auto };

// 显式要求的数值核对失败，不能用 CPU 重跑掩盖不一致。
struct AuditMismatch : std::runtime_error { using std::runtime_error::runtime_error; };

// 缺省为 auto。auto 和显式 gpu 均先试 GPU，失败时报告原因并回退原生 CPU。
inline Backend requestedBackend(std::string_view name)
{
    if (name == "cpu") return Backend::Cpu;
    if (name == "auto" || name.empty()) return Backend::Auto;
    return Backend::Gpu;
}

// 返回后端的规范小写名称，供运行日志区分自动与显式请求。
inline const char* backendName(Backend backend)
{
    if (backend == Backend::Cpu) return "cpu";
    if (backend == Backend::Auto) return "auto";
    return "gpu";
}

// Each mode supplies the portion safe to retry. FacetRT can restart its full
// radiation pass. FacetEB uses this for device setup; later retries are stage-local.
template<class Cpu, class Gpu, class OnFallback>
decltype(auto) runBackend(Backend backend, Cpu&& cpu, Gpu&& gpu, OnFallback&& fallback)
{
    if (backend == Backend::Cpu) return std::forward<Cpu>(cpu)();
    try {
        return std::forward<Gpu>(gpu)();
    } catch (const AuditMismatch&) {
        throw;
    } catch (const std::exception& error) {
        std::forward<OnFallback>(fallback)(error);
    }
    return std::forward<Cpu>(cpu)();
}

} // namespace histream::facet
