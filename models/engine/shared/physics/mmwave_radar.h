// ==========================================================================
// 文件：mmwave_radar.h
// 功能：三维主动毫米波雷达（FMCW 成像雷达点云）模拟的 CPU 核心（与求解模式无关）。
//   输入三角网格场景（rayscene::Input）与逐网格表面属性，按 configuration.mmwave 生成车载/固定站/无人机的逐帧
//   雷达数据立方体（距离 × 方位 × 俯仰），经 CA-CFAR 检测得到点云。
// 输出：<fileName>.las（全部帧，LAS 1.2）、<fileName>_points.csv（逐点距离/角度/径向速度/RCS/SNR）、
//   <fileName>_ra_fNNN.tif（可选，逐帧距离–方位 SNR 图）、<fileName>_summary.json。
// 物理与配置见 mmwave_config.h 与 mmwave_radar.cpp 文件头。
// 调用方：raytracing/raytracing_mmwave.cpp（RayTracing 模式）。
// ==========================================================================

#pragma once

#include "mmwave_config.h"
#include "ray_scene.h"

#include <functional>
#include <string>
#include <vector>

namespace histream::mmwave {

// 表面类别与 histream::mw3d::SurfaceKind 同一编码；-1 = 对微波透明（火焰/雾等参与介质）。
struct MeshProps {
    int kind{6};                 // 0 土壤 1 植被 2 水 3 建筑 4 木质 5 金属 6 其他，-1 透明
    double soilMoisture{0.25};   // m³ m⁻³（土壤）
    double temperatureK{293.15}; // 表面温度（水体介电用）
};

struct SceneInput {
    rayscene::Input geometry;     // geometry.ground 标记地面网格
    std::vector<MeshProps> props; // 与 geometry.meshes 一一对应
};

struct Result {
    int frames{0};
    long long raysPerFrame{0};
    long long detections{0};
    std::vector<std::string> files;
    std::vector<std::string> warnings;
};

using Progress = std::function<void(double fraction)>;

// 射线行进到的第一个不透明表面（未命中时 hit = false）。
struct SurfaceHit {
    bool hit{false};
    MeshProps props;
    bool ground{false};
    raytracing::Vector3 point{}, normal{};  // normal 已翻到入射方一侧
    double distance{0.0};
};

// 射线行进途中的植被：distance 为距离（m），leafArea 为沿射线的单面叶面积（m² m⁻²，叶片三角形为 1/|cos|，
// 体元为 LAD × 段长），spread 为该样本在距离向的展宽（m，体元段长；叶片三角形为 0）。
using VegetationVisitor = std::function<void(double distance, double leafArea, double spread)>;

// 散射场景：几何查询（rayscene::ActiveGeometry）+ 射线行进。三角网格（RayTracing、FacetRT/FacetEB）与体元
// （VoxelRT/VoxelEB）各自实现；表面散射、雷达方程、成像与检测共用 simulate。
class ScatterScene : public rayscene::ActiveGeometry {
public:
    // 沿 dir（单位向量）行进到第一个不透明表面，途中植被按距离顺序回调 onVegetation（可为空）；透明介质穿过。
    virtual SurfaceHit walk(const raytracing::Vector3& origin, const raytracing::Vector3& dir, double maxRange,
                            int maxLeafHits, const VegetationVisitor& onVegetation) const = 0;
    // 2026-12-15：场景自带的诊断（JSON 对象文本，空 = 无），写入摘要的 "sceneDiagnostics"。体元场景用来注明土壤
    //   含水量的来源与范围（逐体元水柱 / 材质）；三角网格场景为空，摘要不变。
    virtual std::string summaryJson() const { return {}; }
};

// 运行模拟并写出产品到 outputDirectory。threads ≤ 0 时取硬件线程数。
// 抛出异常：场景为空、输出文件无法写入。
Result simulate(const Config& config, SceneInput scene, const std::string& outputDirectory, int threads,
                const Progress& progress = {});
// 同上，场景由调用方实现（体元等）。
Result simulate(const Config& config, const ScatterScene& scene, const std::string& outputDirectory, int threads,
                const Progress& progress = {});

}  // namespace histream::mmwave
