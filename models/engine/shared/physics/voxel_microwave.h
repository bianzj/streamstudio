// ==========================================================================
// 文件：voxel_microwave.h
// 功能：体元模式（VoxelRT / VoxelEB，GPU 与 CPU 路径共用）的三维被动微波正演成像。
// 物理链路（与 PixelRT / PixelEB 共用 shared/imaging/physics/microwave.h）：
//   1. 沿传感器射线做 NanoVDB 逐格 DDA 遍历（cpu_voxel_ray.h visitVoxelSegments）；
//   2. 植被浑浊介质体元：按局地 LAD × 段长 Δs 累加微元光深 Δτ = b · ΔVWC，积分上行发射
//      ΔT_B = γ_above · (1 - ω)(1 - e^{-Δτ}) · T_v（与一维 τ–ω 精确退化一致）；
//   3. 固体/土壤/水体/建筑/木质/金属不透明体元：取局地表面法向计算局地入射角，调用
//      microwaveSoilSurface / microwaveWaterSurface / microwaveDielectricSurface 求局地 (e_h, e_v)；
//   4. 沿镜面反射方向追一条二次 DDA 射线，积分冠层下行发射、相邻墙面/坡面二次辐射与天空背景，
//      经 (1 - e_p) 反射并叠加表面发射；
//   5. 经 microwaveRotatePolarization 将局地 (h_loc, v_loc) 旋转到传感器全局 (H, V) 极化基。
// 输出：按 FileIO::writeTIFData 写出 *_v_mw.tif（每波段 H/V 两通道，K），不改动光学/热红外产物。
// ==========================================================================

#pragma once

#include "microwave_3d.h"
#include "../geometry/meshio.h"
#include "../geometry/instanceio.h"
#include "../geometry/voxelio.h"
#include "../histream/structs.h"
#include "../histream/structs_cg.h"
#include "cpu_voxel_ray.h"

#include <Eigen/Dense>
#include <glm/glm.hpp>
#include <string>
#include <vector>

class FileIO;

namespace histream::mw3d {

// 每个体元的微波状态快照（由 VoxelRT 或 VoxelEB 的 GPU/CPU 路径提供）。
struct VoxelTempState {
    float sunlitK{300.0f};
    float shadedK{300.0f};
    float sunlitFraction{0.5f};  // [0, 1]；< 0 时取向阳/背阴均值
};

// 渲染一幅三维体元被动微波影像所需的全部只读场景视图。
struct VoxelSceneView {
    const nanovdb::Int32Grid* grid{nullptr};
    const std::vector<VoxelLink>* voxels{nullptr};
    const std::vector<MeshLink>* meshes{nullptr};
    const std::vector<InstanceLink>* instances{nullptr};
    const std::vector<Canopy>* canopies{nullptr};
    const std::vector<SoilSet>* soilsets{nullptr};
    const std::vector<Thermal>* thermals{nullptr};   // 可选（VoxelRT 静态温度）
    const std::vector<VoxelTempState>* voxelTemps{nullptr}; // 可选（VoxelEB 求解温度）
    const std::vector<float>* voxelSoilMoisture{nullptr};   // 可选（逐体元土壤水分）
    const std::vector<SurfaceKind>* meshKindOverrides{nullptr}; // 可选（按 meshId 细分 Wood/Metal）
    float bsmSmc{0.25f};
    glm::ivec3 voxelSizeXzy{0, 0, 0};
    float voxelLengthM{1.0f};
};

// 观测相机与输出元数据（正射投影传入 orthCx/orthCy；透视或 UAV 投影传空向量）。
struct VoxelViewRequest {
    SensorMatrix sensor;
    int width{0};
    int height{0};
    bool perspective{false};
    Eigen::VectorXd orthCx;
    Eigen::VectorXd orthCy;
    Angle angle;
    float time{-1.0f};
    int kpos{-1};
    std::string outputDir;
    int threads{0};
};

// 作用：对单条射线执行三维体元被动微波 τ–ω + 极化 Fresnel + 一次镜面反射积分。
// 输出：outTb[2*b] = H 极化亮温 (K)，outTb[2*b+1] = V 极化亮温 (K)；命中场景返回 true，纯天空返回 false。
// atmosphere 非空时，朝上方向的天空项取微波大气下行亮温 T_dn（否则取 cfg.skyBrightnessK）；结果仍为地表出射（TOC）。
bool traceVoxelMicrowaveRay(const VoxelSceneView& scene,
                            const Config& cfg,
                            const glm::vec3& originIndex,
                            const glm::vec3& direction,
                            std::vector<double>& outTb,
                            const std::vector<stream::MicrowaveAtmosphereBand>* atmosphere = nullptr);

// 作用：渲染整幅三维体元被动微波 GeoTIFF（*_v_mw.tif）。未启用时直接返回 true（零开销）。
bool renderAndWriteVoxelMicrowave(const VoxelSceneView& scene,
                                  const Config& cfg,
                                  const VoxelViewRequest& req,
                                  FileIO& io);

// 作用：对单条射线执行三维体元主动微波 SAR 积分（植被双向衰减 + WCM 体散射 + 表面 Oh/Bragg/Fresnel + 二面角双次反射）。
// 输出：outLinear[3*b + 0/1/2] = 线性 VV / VH / HH σ⁰（m² m⁻²）；命中场景返回 true，纯天空返回 false。
bool traceVoxelRadarRay(const VoxelSceneView& scene,
                        const RadarConfig& cfg,
                        const glm::vec3& originIndex,
                        const glm::vec3& direction,
                        std::vector<double>& outLinear);

// 作用：渲染整幅三维体元主动微波 SAR GeoTIFF（*_v_sar.tif，每波段 VV/VH/HH dB）。未启用时直接返回 true（零开销）。
bool renderAndWriteVoxelRadar(const VoxelSceneView& scene,
                              const RadarConfig& cfg,
                              const VoxelViewRequest& req,
                              FileIO& io);

// 体元解析辅助（微波、激光雷达、毫米波雷达共用；实现见 voxel_microwave.cpp）。
namespace voxelscene {
// 命中的“面元体元”（faceId == 1）按入射轴取对应面的子记录；其余返回命中体元本身。越界返回 voxels.size()。
std::size_t resolveSurfaceCell(const std::vector<VoxelLink>& voxels, const voxelrt::OccupiedVoxelHit& hit);
// 体元 → 实例 → 网格号；无效返回 -1。
int meshIdForVoxel(const VoxelSceneView& scene, std::size_t cell);
// 网格的表面类别（优先 meshKindOverrides）。
SurfaceKind classifyVoxel(const VoxelSceneView& scene, int meshId);
// 植被网格的冠层是否为火焰/雾等参与介质（structureType ≥ 2）。
bool isParticipatingSmokeOrFog(const VoxelSceneView& scene, const MeshLink& mesh);
// 叶面积密度（m² m⁻³）：几何体元化的 leafDensity，否则冠层 density。
double voxelLad(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh);
double voxelTemperatureK(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh);
double voxelSoilMoisture(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh);
// 命中表面的法向（翻到入射方一侧）。
glm::vec3 resolveNormal(const VoxelLink& voxel, const voxelrt::OccupiedVoxelHit& hit, const glm::vec3& rayDir);
}  // namespace voxelscene

// 作用：从 VoxelRT/VoxelEB 工程的 propxmls / meshLinks 构造每网格的 SurfaceKind 细分类（识别木质/金属船体）。
std::vector<SurfaceKind> classifyVoxelMeshes(const MeshIO& meshio,
                                             const std::vector<PropertyXml>& propxmls);

}  // namespace histream::mw3d
