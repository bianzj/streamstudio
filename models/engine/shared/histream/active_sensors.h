// ==========================================================================
// 文件：active_sensors.h
// 功能：引擎侧主动传感器（激光雷达、毫米波雷达）的公共装配：
//   1. laserSpectra：按激光波长重解场景用到的材质光谱（Compo::resolveSpectrals，与光学成像同一规则），
//      RayTracing 与体元模式共用；
//   2. runVoxelActiveSensorsForEngine：VoxelRT / VoxelEB（GPU 与原生 CPU）全部节点之后运行一次激光雷达与毫米波雷达，
//      由 Engine::run 调用；VoxelEB GPU 可传入能量平衡后的体元温度与土壤水分（毫米波水体/土壤介电用）。
// ==========================================================================

#pragma once

#include "structs.h"
#include "structs_cg.h"
#include "../physics/voxel_microwave.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

class FileIO;
class VoxelrtIO;
class VoxelebIO;
struct OptCoeff;

namespace histream::active {

// 作用：激光波长处各材质的 {反射率, 透射率}（下标 = spectralxmls 顺序 = MeshLink.spectralId）。used 为空时全部解析，
//   否则只解析 used[id] 为真的材质（其余取 {0.2, 0}）。面板数值光谱（CUSTOM）只给到传感器波段，激光波长在传感器
//   光学波段范围外时取最近波段并写 warning；解析失败按 {0.2, 0} 并写 warning。log 为日志前缀（如 "LIDAR"）。
std::vector<std::array<double, 2>> laserSpectra(const std::vector<SpectralXml>& materials,
                                                const std::vector<float>& sensorWaves,
                                                const OptCoeff& coefficients,
                                                double wavelengthNm,
                                                const std::vector<char>& used,
                                                std::vector<std::string>& warnings,
                                                const char* log);

// 作用：体元模式的激光雷达与毫米波雷达（未启用时直接返回；失败只写 warning）。rt 与 eb 二选一。
//   voxelTemps / voxelSoilMoisture 可为空（毫米波水体温度回退材质热属性，土壤水分回退材质值）。
void runVoxelActiveSensorsForEngine(FileIO& io, VoxelrtIO* rt, VoxelebIO* eb,
                                    const std::vector<mw3d::VoxelTempState>* voxelTemps,
                                    const std::vector<float>* voxelSoilMoisture, int threads);

}  // namespace histream::active
