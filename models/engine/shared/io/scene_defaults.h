#pragma once

// 三维工程控制项的缺键值，与前端 SCENE_FALLBACKS 和标准画质预设一致。
namespace stream::scene_defaults {
inline constexpr int voxelCollisionOrders = 3;
inline constexpr int shortwaveScatteringOrders = 2;
inline constexpr char soilInertiaHistory[] = "full";
inline constexpr char radiationSolver[] = "accelerated";
}
