// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: protocol/engine.json
// Regenerate: node tools/generate-engine-protocol.mjs
#pragma once

#include <array>
#include <string_view>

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

struct SolverDescriptor {
  std::string_view id;
  std::string_view family;
  std::string_view physics;
  std::string_view domain;
  std::string_view label;
  std::string_view legacy;
};

inline constexpr std::array<SolverDescriptor, 7> kSolvers = {{
  {"facetrt", "facet", "rt", "scene", "FacetRT", "eFacetRT"},
  {"faceteb", "facet", "eb", "scene", "FacetEB", "eFacetEB"},
  {"voxelrt", "voxel", "rt", "scene", "VoxelRT", "eVoxelRT"},
  {"voxeleb", "voxel", "eb", "scene", "VoxelEB", "eVoxelEB"},
  {"pixelrt", "pixel", "rt", "pixel", "PixelRT", "ePixelRT"},
  {"pixeleb", "pixel", "eb", "pixel", "PixelEB", "ePixelEB"},
  {"raytracing", "ray", "rt", "scene", "RayTracing", "eRaytracing"},
}};

inline constexpr std::array<std::string_view, 7> kSolverIds = {"facetrt", "faceteb", "voxelrt", "voxeleb", "pixelrt", "pixeleb", "raytracing"};

struct SolverAlias {
  std::string_view alias;
  std::string_view id;
};

inline constexpr std::array<SolverAlias, 21> kSolverAliases = {{
  {"facetrt", "facetrt"},
  {"efacetrt", "facetrt"},
  {"facet-rt", "facetrt"},
  {"faceteb", "faceteb"},
  {"efaceteb", "faceteb"},
  {"facet-eb", "faceteb"},
  {"voxelrt", "voxelrt"},
  {"evoxelrt", "voxelrt"},
  {"voxel-rt", "voxelrt"},
  {"voxeleb", "voxeleb"},
  {"evoxeleb", "voxeleb"},
  {"voxel-eb", "voxeleb"},
  {"pixelrt", "pixelrt"},
  {"epixelrt", "pixelrt"},
  {"pixel-rt", "pixelrt"},
  {"pixeleb", "pixeleb"},
  {"epixeleb", "pixeleb"},
  {"pixel-eb", "pixeleb"},
  {"raytracing", "raytracing"},
  {"eraytracing", "raytracing"},
  {"ray-tracing", "raytracing"},
}};

inline bool asciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + ('a' - 'A')) : a[i];
    const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] + ('a' - 'A')) : b[i];
    if (ca != cb) return false;
  }
  return true;
}

inline const SolverDescriptor* findSolver(std::string_view raw) noexcept {
  for (const auto& pair : kSolverAliases) {
    if (asciiEqualsIgnoreCase(raw, pair.alias)) {
      for (const auto& solver : kSolvers) {
        if (solver.id == pair.id) return &solver;
      }
    }
  }
  return nullptr;
}

inline std::string_view canonicalSolverMode(std::string_view raw) noexcept {
  const auto* solver = findSolver(raw);
  return solver ? solver->id : std::string_view{};
}

inline std::string_view legacySolverMode(std::string_view raw) noexcept {
  const auto* solver = findSolver(raw);
  return solver ? solver->legacy : std::string_view{};
}

inline bool isPixelSolver(std::string_view raw) noexcept {
  const auto* solver = findSolver(raw);
  return solver != nullptr && solver->domain == "pixel";
}

inline bool isSceneSolver(std::string_view raw) noexcept {
  const auto* solver = findSolver(raw);
  return solver != nullptr && solver->domain == "scene";
}

} // namespace protocol
} // namespace stream_engine
