#pragma once

#include <cstddef>

// 退出码与阈值只在 protocol/engine.json 定义一次；本头提供引擎内部使用的别名。
// 改协议请改 JSON，再运行 node tools/generate-engine-protocol.mjs。
#include "engine_protocol_generated.h"

namespace stream_engine {

inline constexpr double kNormalUnconvergedFraction = protocol::kNormalUnconvergedFraction;
inline constexpr double kDefaultMaxUnconvergedFraction = protocol::kDefaultMaxUnconvergedFraction;
inline constexpr int kEnergyConvergenceWarningExit = protocol::kConvergenceWarningExit;
inline constexpr int kEnergyConvergenceAbortExit = protocol::kConvergenceAbortExit;

enum class EnergyConvergence { Passed, Warning, Aborted };

constexpr bool validMaxUnconvergedFraction(double maximum)
{
    return maximum >= kNormalUnconvergedFraction && maximum <= 1.0;
}

constexpr double unconvergedFraction(std::size_t failed, std::size_t total)
{
    return total == 0 ? 0.0 : static_cast<double>(failed) / static_cast<double>(total);
}

constexpr EnergyConvergence classifyEnergyConvergence(std::size_t failed, std::size_t total, double maximum)
{
    const double fraction = unconvergedFraction(failed, total);
    if (fraction > maximum) return EnergyConvergence::Aborted;
    if (fraction >= kNormalUnconvergedFraction) return EnergyConvergence::Warning;
    return EnergyConvergence::Passed;
}

// 健壮优先（2026-12-01）：FacetEB、VoxelEB 与 PixelEB 一样，未收敛比例超过 maximum 不再中止整次运行，
// 而是降为 Warning（结果可疑，已标注），照常提交本节点状态、写出本节点产品并继续后面的节点。
// exceededMaximum 记录“是否超过了 maximum”，写进诊断 JSON（exceedsMaxUnconvergedFraction），
// 供界面与日志区分“普通警告（1%–maximum）”和“严重未收敛（> maximum）”。
// 退出码 6（kEnergyConvergenceAbortExit）与 Aborted 枚举值保留给旧引擎的清单与测试，现在没有任何模式会产生它。
struct EnergyConvergenceDecision {
    EnergyConvergence status;
    bool exceededMaximum;
};

constexpr EnergyConvergenceDecision classifyEnergyConvergenceRobust(std::size_t failed, std::size_t total, double maximum)
{
    const auto classified = classifyEnergyConvergence(failed, total, maximum);
    if (classified == EnergyConvergence::Aborted) return {EnergyConvergence::Warning, true};
    return {classified, false};
}

constexpr const char* energyConvergenceStatus(EnergyConvergence value)
{
    if (value == EnergyConvergence::Aborted) return "aborted";
    if (value == EnergyConvergence::Warning) return "warning";
    return "passed";
}

} // namespace stream_engine
