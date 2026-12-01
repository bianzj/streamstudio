// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: protocol/engine.json
// Regenerate: node tools/generate-engine-protocol.mjs
#pragma once

namespace stream_engine {
namespace protocol {

inline constexpr int kExitOk = 0;
inline constexpr int kExitFailed = 1;
inline constexpr int kExitNonConverged = 2;
inline constexpr int kExitResources = 3;
inline constexpr int kExitInitialization = 4;
inline constexpr int kExitDeviceQuery = 5;
inline constexpr int kExitConvergenceAborted = 6;
inline constexpr int kExitUsage = 64;

inline constexpr double kNormalUnconvergedFraction = 0.01;
inline constexpr double kDefaultMaxUnconvergedFraction = 0.5;
inline constexpr int kConvergenceWarningExit = 2;
inline constexpr int kConvergenceAbortExit = 6;

} // namespace protocol
} // namespace stream_engine
