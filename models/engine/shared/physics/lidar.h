// ==========================================================================
// 文件：lidar.h
// 功能：三维激光雷达（LiDAR）点云/全波形模拟的 CPU 核心（与求解模式无关）。
//   输入一组三角网格实例（局部坐标三角形 + 实例变换）和逐网格的激光波长光学属性，按 configuration.lidar
//   生成脉冲（机载线扫/圆锥、地基全景、星载大光斑），在共用的 TriangleBvh 上追踪光斑子射线，
//   输出 LAS 1.2 点云（*.las）、摘要（*_summary.json），可选全波形（*_waveforms.bin）与星载光斑高度指标（*_footprints.csv）。
// 坐标：世界坐标与 RayTracing 场景一致（原点在场景水平中心，x = 北 − Sx/2，y = 高，z = 东 − Sy/2）；
//   输出 LAS 的 X = 东、Y = 北、Z = 高（工程局部坐标 + Config::origin*）。
// 健壮优先：单个脉冲的数值异常只丢弃该脉冲并计数；整体失败由调用方捕获并写 warning。
// 物理与配置见 lidar_config.h；调用方：raytracing/raytracing_lidar.cpp（RayTracing 模式）。
// ==========================================================================

#pragma once

#include "lidar_config.h"
#include "ray_scene.h"

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace histream::lidar {

// 表面类别：与 histream::mw3d::SurfaceKind 同一编码（RayTracing 的 microwaveKindByMesh 直接沿用）；
// -1 = 对激光透明（火焰/雾等参与介质，射线穿过）。
enum SurfaceCode : int {
    kSoil = 0, kVegetation = 1, kWater = 2, kBuilding = 3, kWood = 4, kMetal = 5, kOther = 6, kTransparent = -1
};

// 逐网格的激光波长光学属性。
struct MeshOptics {
    double reflectance{0.2};    // 激光波长的半球反射率（按朗伯后向处理）
    double transmittance{0.0};  // 激光波长透射率（叶片）；0 = 不透明
    int kind{kOther};           // SurfaceCode
    bool ground{false};         // 地面/背景网格（用于离地高度、分类和平台高度基准）
};

struct SceneInput {
    std::vector<std::vector<raytracing::Triangle>> meshes;  // 局部坐标三角形
    std::vector<raytracing::Instance> instances;            // 网格下标 + 局部↔世界变换
    std::vector<MeshOptics> optics;                         // 与 meshes 一一对应
    double sizeNorth{100.0};                                // 场景南北范围 Sx（m）
    double sizeEast{100.0};                                 // 场景东西范围 Sy（m）
};

struct Result {
    long long pulses{0};
    long long pulsesWithReturn{0};
    long long points{0};
    long long droppedPulses{0};
    std::vector<std::string> files;      // 写出的文件（绝对路径）
    std::vector<std::string> warnings;
};

// 一条光斑子射线上的一次回波贡献。value = 子射线权重 × T² × ρ × |cosθ|（T 为到达该处的单程透过，
// 不含大气与距离因子，由核心统一乘上）。
struct SubRayReturn {
    double range;
    double value;
    int kind;     // SurfaceCode
    bool ground;
};

// 场景模型：几何查询（rayscene::ActiveGeometry）+ 子射线追踪。三角网格（RayTracing、FacetRT/FacetEB）与
// 体元（VoxelRT/VoxelEB，浑浊介质）各自实现，扫描、波形、回波检测与写出共用 simulate。
class SceneModel : public rayscene::ActiveGeometry {
public:
    // 沿 dir（单位向量，世界坐标）追踪一条子射线，按距离顺序追加回波到 out。
    virtual void traceSubRay(const raytracing::Vector3& origin, const raytracing::Vector3& dir, double weight,
                             double maxRange, bool leafTransmission, int maxInteractions,
                             std::vector<SubRayReturn>& out) const = 0;
};

// fraction ∈ [0,1]
using Progress = std::function<void(double fraction)>;

// 运行模拟并写出产品到 outputDirectory。threads ≤ 0 时取硬件线程数。
// 抛出异常：场景为空、输出文件无法写入。
Result simulate(const Config& config, SceneInput scene, const std::string& outputDirectory, int threads,
                const Progress& progress = {});
// 同上，场景由调用方实现（体元等）。
Result simulate(const Config& config, const SceneModel& scene, const std::string& outputDirectory, int threads,
                const Progress& progress = {});

}  // namespace histream::lidar
