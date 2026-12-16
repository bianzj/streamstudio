// ==========================================================================
// 文件：facet_image.h
// 功能：面元引擎（FacetRT / FacetEB）的传感器成像（2026-12-11，从服务端 JS 出图 server.mjs
//   writeRadiosityTiffForAngle 迁入引擎）。GPU（facetrt_vulkan.cpp renderFacetImage + image.comp）为主路径，
//   本文件的原生 CPU 渲染器（OpenMP + raytracing/cpu_ray_bvh）为回退：GPU 不可用、初始化失败或成像中途失败时，
//   剩余视角改用 CPU 并写 warning（健壮优先）。逐像元物理与相机几何是单源核 facet_view_optics.h，
//   两条路径编译同一份源码；天空像元与大气校正在主机上用 atmosphere_lut.h（与体元引擎同一实现）。
// 主要模块：
//   1. SceneData / Settings / Request：场景（几何、水面材质）、工程成像配置、一个节点（RT 即唯一节点）的状态
//   2. makeCamera：工程传感器 → FvoCamera（平行投影拟合地面四角，透视按位置与视场）
//   3. CpuRenderer：BVH 最近命中 + 阴影线 + 单源核
//   4. writeImages：逐视角渲染（GPU → 失败回退 CPU）→ 天空/大气 → FileIO::writeTIFData（文件名与统计表
//      与体元引擎同一套）
// ==========================================================================
#pragma once

#include "facetrt_vulkan.h"
#include "facet_view_optics_cpp.h"
#include "microwave_3d.h"
#include "../histream/structs.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class ProjectJson;
class FileIO;

namespace facetimage {

// 方向性表面（按观测方向换算影像值的面元）：
//   kind 1 = 水面（与 VoxelEB/VoxelRT 的 waterSet 同键同缺省；brdfModel 0 为朗伯，不换算）；
//   kind 2 = 背景土壤 Hapke（strength = 场景 backgroundAngularStrength > 0）。
// 逐波段 ρ、τ 取法与引擎求解相同（光学 ρ 在成像时再乘每面元纹理因子）。
struct SurfaceModel {
    int kind{1};
    int brdfModel{0};
    float refractiveIndex{1.333f};
    float slopeVariance{0.0f};
    float diffuseFraction{0.02f};
    float strength{0.0f};
    std::vector<float> reflectance;
    std::vector<float> transmittance;
};
using WaterMaterial = SurfaceModel;

// 场景：几何（每面元 3 个顶点）、每面元方向性表面槽（空 = 没有；-1 = 普通面元）与反射率纹理因子、
// 方向性表面表、Hapke 反照率表（directional[101×65]、bihemispherical[101]、thermal[101]，有 Hapke 地面时才有）、
// 工程场景尺寸。
// 三维被动/主动微波的面元材质摘要（仅配置启用 microwave.enabled 或 radar.enabled 时填充；缺省为空，零开销）。
struct MicrowaveFacetMaterial {
    histream::mw3d::SurfaceKind kind{histream::mw3d::SurfaceKind::Other};
    float soilMoisture{0.25f};
};

struct SceneData {
    const std::vector<facetvk::Vertex>* vertices{nullptr};
    uint32_t facetCount{0};
    std::vector<int32_t> surfaceSlot;
    std::vector<float> textureFactor;
    std::vector<SurfaceModel> surfaces;
    std::vector<float> hapkeTable;
    std::vector<int32_t> microwaveSlot;
    std::vector<MicrowaveFacetMaterial> microwaveMaterials;
    float sceneWidth{1.0f};   // 工程 scene.x（南北，世界 X）
    float sceneDepth{1.0f};   // 工程 scene.y（东西，世界 Z）
    float boundingRadius{1.0f}; // 顶点到原点的最大距离（平行投影视线起点用）
};

// 工程成像配置（与原 JS 出图同一套取值规则）。
struct Settings {
    bool enabled{true};             // sensor.image
    bool energyBalance{false};
    bool temperatureOutput{false};  // EB 且 sensor.temperature：只出 1 个温度波段
    int width{512};
    int height{512};
    bool perspective{false};
    float fov{60.0f};
    std::array<float, 3> sensorWorld{0.0f, 0.0f, 3000.0f}; // positionX、positionY、height（工程坐标）
    std::vector<std::array<float, 2>> viewAngles;          // {VZA, VAA}，度
    std::vector<float> wavelengths;                        // 引擎求解的波段
    float thermalOutputWavelength{10500.0f};
    AtmosphereXml atmosphere;
    float skyTemperature{250.0f};
    int skyAngularModel{0};
    float rtSunZenith{0.0f};        // 工程光照角（FacetRT 文件名与元数据）
    float rtSunAzimuth{0.0f};
    histream::mw3d::Config microwave; // 配置级三维被动微波（不在界面显式展示，缺省关闭）
    histream::mw3d::RadarConfig radar; // 配置级三维主动微波 SAR（不在界面显式展示，缺省关闭）
};
Settings readSettings(const ProjectJson& project, bool energyBalance, const std::vector<float>& wavelengths);

// 一个节点的输入。states：[band][facet*4]（正面受光、正面阴影、背面受光、背面阴影）；温度输出时为温度（1 个波段）。
struct Request {
    const float* states{nullptr};
    size_t bandCount{0};
    std::vector<uint8_t> bandThermal;      // 与求解一致的热红外判定（每波段）
    std::vector<float> sideTemperature;    // [facet*4] 受光/阴影温度（方向性表面的热红外换算用；没有时可空）
    std::vector<float> beam;               // 每波段法向直射 × 输出缩放（水面耀斑、Hapke 光束用）
    float windSpeed{0.0f};
    float sunZenith{0.0f};
    float sunAzimuth{0.0f};
    float time{-1.0f};                     // EB 儒略时（DOY + 日小数）；RT 为 -1
    float skyTemperature{250.0f};          // 天空像元（透视）用的天空温度
    float airTemperature{-1.0f};
};

// 渲染输入（GPU 与 CPU 共用；表格布局与 facet_image.glsl 一致）。
struct RenderInput {
    const SceneData* scene{nullptr};
    const Request* request{nullptr};
    fvo::FvoCamera camera{};
    std::array<float, 40> params{};        // facet_image.glsl Params 布局
    std::vector<float> bandTable;          // 每波段 4 个：波长、热红外、beam、0
    std::vector<float> materialTable;      // 每方向性表面槽 4 + 2*bands：kind 码、参数 3 个、ρ[b]、τ[b]
    uint32_t materialStride{0};
    bool sunUp{false};
    bool temperatureOutput{false};          // states 是受光/阴影温度（不做水面换算）
    float shadowEps{1.0e-4f};
};

// GPU 渲染：返回 [band][pixel]；抛异常即视为 GPU 失败（调用方回退 CPU）。
using GpuRenderer = std::function<std::vector<float>(const RenderInput&)>;

class CpuRenderer {
public:
    explicit CpuRenderer(const SceneData& scene);
    ~CpuRenderer();
    std::vector<float> render(const RenderInput& input) const;
    // 三维面元被动微波正演成像：半透明植被叶片 τ–ω 穿透 + 不透明表面 Fresnel/极化旋转 + 一次镜面反射。
    std::vector<float> renderMicrowave(const RenderInput& input, const histream::mw3d::Config& mw) const;
    // 三维面元主动微波 SAR 正演成像：半透明叶片 WCM 双向衰减 + 体散射、不透明表面 Oh/Bragg/介电粗糙面、
    // 二面角（墙面/船体–地面/水面）二次弹跳与极化基旋转；返回 [3*band][pixel]（VV/VH/HH，dB）。
    std::vector<float> renderRadar(const RenderInput& input, const histream::mw3d::RadarConfig& radar) const;
private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

// 一个节点成像的结果：写出的 TIFF、warning、实际后端（gpu / cpu / gpu+cpu）。
struct Result {
    std::vector<std::string> files;
    std::vector<std::string> warnings;
    std::string backend;
};

// 状态：GPU 是否已因失败停用（跨节点保持）、CPU 渲染器（首次需要时才建 BVH）。
struct State {
    bool gpuDisabled{false};
    std::string gpuFailure;
    std::unique_ptr<CpuRenderer> cpu;
};

// 逐视角成像并写出 GeoTIFF 与 result_statistics_<facetrt|faceteb>.csv。
Result writeImages(const Settings& settings, const SceneData& scene, const Request& request,
                   const std::string& outputDirectory, FileIO& io, const GpuRenderer& gpu, State& state);

// 每面元方向性表面槽与表面表等由调用方填充；本函数算顶点外接半径并检查尺寸。
void finalizeScene(SceneData& scene);

// 材质表 kind 码（RenderInput.materialTable 每槽第 0 个 float；facet_image.glsl 同值）：
//   0 = 朗伯水面（不换算），1 = Cox–Munk 水面，2 = Hapke 背景。
constexpr float kSurfaceLambert = 0.0f, kSurfaceWater = 1.0f, kSurfaceHapke = 2.0f;

} // namespace facetimage
