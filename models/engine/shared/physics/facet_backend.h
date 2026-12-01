#pragma once

#include <exception>
#include <string_view>
#include <utility>

namespace histream::facet {

enum class Backend { Cpu, Gpu, Auto };

inline Backend requestedBackend(std::string_view name)
{
    if (name == "cpu") return Backend::Cpu;
    if (name == "auto") return Backend::Auto;
    return Backend::Gpu;
}

inline const char* backendName(Backend backend)
{
    if (backend == Backend::Cpu) return "cpu";
    if (backend == Backend::Auto) return "auto";
    return "gpu";
}

// Each mode supplies the portion safe to retry. FacetRT can restart its full
// radiation pass, while FacetEB switches only before stepping its history.
template<class Cpu, class Gpu, class OnFallback>
decltype(auto) runBackend(Backend backend, Cpu&& cpu, Gpu&& gpu, OnFallback&& fallback)
{
    if (backend == Backend::Cpu) return std::forward<Cpu>(cpu)();
    try {
        return std::forward<Gpu>(gpu)();
    } catch (const std::exception& error) {
        if (backend != Backend::Auto) throw;
        std::forward<OnFallback>(fallback)(error);
    }
    return std::forward<Cpu>(cpu)();
}

} // namespace histream::facet
