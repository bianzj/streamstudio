// 对索引区间分块执行 CPU 工作，支持协作取消与跨线程异常转交。

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace histream::cpu {

// A running chunk can finish after cancellation or failure. A callback exception
// is rethrown on the caller's thread after all OpenMP workers finish.
template <typename Body>
bool parallelRanges(std::size_t count, std::size_t grain, int threads, Body&& body,
                    const std::atomic<bool>* cancelled = nullptr)
{
#ifndef _OPENMP
    // Without OpenMP in the calling source file the pragma below is silently ignored and the loop
    // runs on one thread (2026-12-09: facetrt_vulkan.cpp was missing from the /openmp file list and
    // the forest FacetRT resampling ran single-threaded for hours). Checked only on instantiation,
    // so files that include this header without calling parallelRanges are unaffected.
    static_assert(std::is_void_v<std::remove_reference_t<Body>>,
                  "histream::cpu::parallelRanges requires the calling source file to be compiled with OpenMP");
#endif
    if (count == 0) return true;
    if (threads < 1) throw std::invalid_argument("OpenMP thread count must be positive");
    if (cancelled && cancelled->load(std::memory_order_relaxed)) return false;
    grain = (std::max)(std::size_t{1}, grain);
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr failure;
    std::mutex failureMutex;
    const auto stopped = [&] {
        return failed.load(std::memory_order_relaxed) || (cancelled && cancelled->load(std::memory_order_relaxed));
    };
#pragma omp parallel num_threads(threads)
    {
        while (!stopped()) {
            auto begin = next.load(std::memory_order_relaxed);
            if (begin == count) break;
            const auto end = begin + (std::min)(grain, count - begin);
            if (!next.compare_exchange_weak(begin, end, std::memory_order_relaxed)) continue;
            try {
                body(begin, end);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(failureMutex);
                if (!failure) failure = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
                break;
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return !cancelled || !cancelled->load(std::memory_order_relaxed);
}

void applyThreadCount(int threads);

} // namespace histream::cpu
