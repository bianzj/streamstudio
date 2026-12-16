// ==========================================================================
// 文件：voxel_active.h
// 功能：体元模式（VoxelRT / VoxelEB，GPU 与原生 CPU 后端）的配置级主动传感器：激光雷达（configuration.lidar）
//   与毫米波雷达（configuration.mmwave）。扫描、波形、回波检测、雷达方程、成像、CFAR 与写出全部复用
//   lidar.cpp / mmwave_radar.cpp；本模块只实现体元场景上的射线行进（NanoVDB 逐格 DDA，cpu_voxel_ray.h）。
// 物理：
//   激光雷达：植被体元为浑浊介质。沿射线每段按 G(μ)·LAD·Δs 分子步（每步光深 ≤ 0.05），子步截获比例
//     p = 1 − e^{−G·LAD·ds}，回波 = 权重 × T2 × ρ × κ(μ) × p（κ = 截获叶片的平均 |cos|，球形分布 2/3，
//     SAIL 分布按 13 类精确求 E[cos²]/G，与三角面元叶片 ρ|cos| 的期望一致）；T2 为双程透过率，逐子步
//     T2 *= e^{−G·LAD·ds} + p·τ²（leafTransmission；2026-12-15 改：单站热点几何去回经同一间隙，期望双程透过
//     E[τ^{2K}] = exp(−G·LAD·L·(1−τ²))，原为单程透过再平方）。
//     不透明体元（土壤、水体、建筑、木质刚体、金属等）按体元面法向取 ρ|cos| 并停止。参与介质（火焰/雾）透明。
//   毫米波雷达：植被体元段的沿射线叶面积 = LAD × 段长（与体元主动微波 SAR 同一折算），距离向展宽 = 段长；
//     不透明体元表面同三角网格版本（mw3d 表面算子 + 极化旋转 + 二面角）。
// 坐标：体元索引 (i, j, k) ↔ 世界坐标（米）：x = (i − halfX)·L、y = j·L、z = (k − halfZ)·L，halfX = ⌊nx/2 + 0.5⌋
//   （与背景实例平移、体元微波相机同一约定）；地面为背景实例的体元（平地背景在 j = −1 层，表面 y = 0）。
// ==========================================================================

#pragma once

#include "lidar_config.h"
#include "mmwave_config.h"
#include "voxel_microwave.h"

#include <array>
#include <string>
#include <vector>

namespace histream::active {

struct VoxelActiveRequest {
    mw3d::VoxelSceneView view;               // 体元场景（与体元微波同一视图；voxelTemps 可选，毫米波水体温度用）
    double sizeNorth{100.0};                 // 工程 scene.x（m）
    double sizeEast{100.0};                  // 工程 scene.y（m）
    lidar::Config lidar;
    mmwave::Config mmwave;
    // 激光波长处的材质反射率/透射率，按 MeshLink.spectralId 下标（lidar.enabled 时需要）。
    std::vector<std::array<double, 2>> laserOptics;
    std::string outputDirectory;
    int threads{0};
    const char* tag{"voxel"};                // 日志前缀（voxelrt / voxeleb）
};

// 运行已启用的激光雷达与毫米波雷达；两者都未启用时直接返回。任何失败只写 warning（健壮优先）。
void runVoxelActiveSensors(const VoxelActiveRequest& request);

}  // namespace histream::active
