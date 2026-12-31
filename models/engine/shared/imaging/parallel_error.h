// ==========================================================================
// 文件：parallel_error.h
// 功能：在 OpenMP 并行区内安全地收集异常，避免异常逸出并行区导致 std::terminate；
//       并提供“健壮优先”的像元级容错与本次运行的可疑项（warning）登记
// 主要模块：
//   1. ParallelError：记录首个异常（capture）、供其余迭代快速跳过（failed）、并行区后重抛（rethrow）；
//      2026-12-01 起另有 tolerate（像元级容错：记数、保留首个错误信息、不中止其余像元）与 report（汇总成一条 warning）
//   2. addRunWarning / runWarnings：线程安全的本次运行可疑项列表，写入 stdout 日志（“警告：”前缀）与 scene_summary.json
// 数据流：image.cpp / inversion.cpp / assimilation.cpp / pixeleb.cpp 的 #pragma omp parallel for 循环体
//          逐像元 try/catch(...) 调用 tolerate() → 循环后 report(阶段名) → 汇总进 scene_summary.json 的 warnings
// 约定（2026-12-01，工业级=健壮优先）：一个像元出错只让该像元无效，不让整次运行中止；阶段级失败
//          （读不到输入文件等）才用 capture/rethrow，由调用方决定是否降级继续
// ==========================================================================

#pragma once

#include <atomic>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace stream {

// 模块：本次运行的可疑项（warning）。线程安全；每条同时写 stdout（服务端按“警告：”前缀识别为 warning 级日志）。
// Run-wide list of suspicious-but-survived events. Every entry is logged and ends up in scene_summary.json
// ("warnings", "degraded"); nothing here changes the exit code.
inline std::mutex& runWarningMutex() { static std::mutex mutex; return mutex; }
// 访问进程内共享的告警列表；并发读写须配合上方互斥量。
inline std::vector<std::string>& runWarningList() { static std::vector<std::string> list; return list; }
// 持锁追加并打印告警，避免并行任务交错写入。
inline void addRunWarning(const std::string& text)
{
    std::lock_guard<std::mutex> lock(runWarningMutex());
    runWarningList().push_back(text);
    std::cout << "[STREAM] 警告：" << text << std::endl;
}
// 在锁保护下复制告警快照，不向外暴露可变列表。
inline std::vector<std::string> runWarnings()
{
    std::lock_guard<std::mutex> lock(runWarningMutex());
    return runWarningList();
}

// 模块：ParallelError（线程安全的首个异常收集器）
// 用法一（阶段级，原有）：并行体内 try/catch(...) 调用 capture()；循环体开头 if (errors.failed()) continue;；
//       并行区结束后在串行代码里调用 rethrow(阶段名)。
// 用法二（像元级，2026-12-01）：每个像元自己 try/catch(...) 调用 tolerate()，该像元保持无效值（NaN/QA 位），
//       其余像元照常计算；并行区结束后调用 report(阶段名) 登记一条 warning，不抛异常、不改退出码。
// FIX(2026-11-24 E1): an exception that leaves an OpenMP parallel region calls std::terminate (no message, abnormal exit).
// Each parallel body catches everything with `catch (...) { errors.capture(); }`; the first error is kept, the remaining
// iterations are skipped (`if (errors.failed()) continue;`) and, after the region, rethrow() raises one
// std::runtime_error with a clear message, so main() prints it and exits with a non-zero code.
// 2026-12-01: a pixel that throws only invalidates itself (tolerate); stage-level failures keep capture/rethrow.
class ParallelError {
public:
    // 读取并行失败标志，供其他任务尽早停止。
    bool failed() const noexcept { return failed_.load(std::memory_order_relaxed); }

    // 在临界区保留首个异常，避免异常跨越 OpenMP 并行区。
    void capture() noexcept
    {
        #pragma omp critical(stream_parallel_error)
        {
            if (!first_) first_ = std::current_exception();
        }
        failed_.store(true, std::memory_order_relaxed);
    }

    // 像元级容错：只记数并保留首个错误，不设置 failed，其余像元继续。
    void tolerate() noexcept
    {
        #pragma omp critical(stream_parallel_error)
        {
            if (!toleratedFirst_) toleratedFirst_ = std::current_exception();
        }
        tolerated_.fetch_add(1, std::memory_order_relaxed);
    }

    // 读取已容忍错误数以生成降级运行统计。
    long long toleratedCount() const noexcept { return tolerated_.load(std::memory_order_relaxed); }

    // 并行区后汇总：有被容忍的像元错误时登记一条 warning（含个数与首个错误信息）；不抛异常。
    void report(const std::string& stage) const
    {
        const long long count = tolerated_.load(std::memory_order_relaxed);
        if (count == 0) return;
        addRunWarning(stage + "：" + std::to_string(count) + " 个像元计算出错，已记为无效值并继续（首个错误：" + describe(toleratedFirst_) + "）");
    }

    // 在并行区外将首个异常与阶段信息合并后抛出。
    void rethrow(const std::string& stage) const
    {
        if (!first_) return;
        throw std::runtime_error(stage + "的并行计算出错并已中止：" + describe(first_));
    }

private:
    // 提取捕获异常的说明，无法识别时使用通用消息。
    static std::string describe(const std::exception_ptr& error)
    {
        std::string what = "未知异常";
        if (!error) return what;
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        return what;
    }

    std::exception_ptr first_, toleratedFirst_;
    std::atomic<bool> failed_{false};
    std::atomic<long long> tolerated_{0};
};

}  // namespace stream
