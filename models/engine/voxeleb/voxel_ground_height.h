#pragma once

// 2026-12-15：土壤体元顶面高度（场景基准面以上，m）。地形经验场（buffer.cpp 的 terrainEnvironment 土壤水分与
//   空气采样高度）与逐体元水柱的列高程（voxel_water_field.cpp，侧向汇流坡度）用同一函数：体元格点 y 与
//   stepsize_height，DEM 地形在体元化后同样由体元 y 表示（GPU 与原生 CPU 同一口径）。
namespace histream::voxeleb {

// 取格点上边界而非中心作为地面高度，基准面以下夹为零。
inline float voxelGroundHeightM(int voxelY, float stepsizeHeight)
{
    const float height = (static_cast<float>(voxelY) + 1.0f) * stepsizeHeight;
    return height > 0.0f ? height : 0.0f;
}

} // namespace histream::voxeleb
