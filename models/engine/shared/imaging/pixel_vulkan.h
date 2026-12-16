// ==========================================================================
// 文件：pixel_vulkan.h
// 功能：像元引擎（PixelRT / PixelEB 成像阶段）的 GPU 执行器（2026-12-11，像元引擎完整 GPU 版本；取代只做 Planck 合成的
//   ThermalVulkan）。着色器 shared/shader/stream/pixel_imaging.comp，物理来自单源核 pixel_canopy.h。
//   设备不可用或任一 Vulkan 调用失败都抛异常；调用方（image.cpp）回退 CPU 并标注（健壮优先）。
//   测试钩子：STREAM_ENGINE_PIXEL_GPU_FAIL=<k> 让第 k 次 render（从 1 起）抛异常，用于验证中途回退。
// ==========================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stream {

// 与 pixel_imaging.comp 的 PxRecord（std430）逐字段对应。
struct PixelGpuRecord {
    std::uint32_t flags = 0;  // bit0 光学，bit1 热红外，bit3 结构化冠层（垄行 / 树冠），bit4 城市，bit5 统计锥，bit6 均质坡面光学；bit0/1 都为 0 = 本像元不在 GPU 上算
    std::int32_t classSlot = 0;
    std::int32_t leafSlot = 0;
    std::int32_t soilSlot = -1;
    float lai = 0, sza = 0, saa = 0, vza = 0, vaa = 0;
    float slope = 0, aspect = 0, moisture = 0, diffuse = 0, skyT = 0;
    float t[4]{};
    std::int32_t extra = 0;
    float reserved = 0;
};
static_assert(sizeof(PixelGpuRecord) == 80, "PixelGpuRecord must match PxRecord in pixel_imaging.comp");

// 城市像元的附加数据（flags bit4），与记录同下标；与 pixel_imaging.comp 的 PxUrbanRecord 对应。
struct PixelGpuUrbanRecord {
    float length = 0, width = 0, height = 0, density = 0, azimuth = 0;
    std::int32_t exchangeSlot = -1;  // −1 = GPU 上逐像元重算视角因子
    float temperatures[8]{};         // 产品顺序：屋顶光照/阴影、墙光照/阴影、街道光照/阴影、叶片光照/阴影
    float pad[2]{};
};
static_assert(sizeof(PixelGpuUrbanRecord) == 64, "PixelGpuUrbanRecord must match PxUrbanRecord in pixel_imaging.comp");

// 与 pixel_imaging.comp 的 PxClass（std430）逐字段对应。
struct PixelGpuClass {
    float hotspot = 0.2f, leafEmissivity = 0.975f, soilFixed = 0.955f, soilWet = -1.0f, groundReflectance = 0.2f;
    std::int32_t soil = 0, hapkeSlot = -1, groundFlat = 0, reference = 1;
};
static_assert(sizeof(PixelGpuClass) == 36, "PixelGpuClass must match PxClass in pixel_imaging.comp");

// 与 pixel_imaging.comp 的 PxGpuStructure（std430）逐字段对应：地类的冠层结构（kind 0 均质、1 垄行、2 树冠）
// 与垄行半球间隙表槽（−1 = 没有表，GPU 上精确计算）。
struct PixelGpuStructure {
    std::int32_t kind = 0, rowTableSlot = -1;
    float rowWidth = 0.5f, rowBlank = 0.5f, rowHeight = 1.0f, rowAzimuth = 0.0f;
    float crownDensity = 0.02f, crownVertical = 3.0f, crownHorizontal = 3.0f, crownBase = 3.0f;
    std::int32_t coneSlot = -1, reserved = 0;  // 统计锥群表槽（−1 = 没有锥）
};
static_assert(sizeof(PixelGpuStructure) == 48, "PixelGpuStructure must match PxGpuStructure in pixel_imaging.comp");

// 每次运行不变的查找表。
struct PixelGpuTables {
    std::vector<PixelGpuClass> classes;   // 256 个，按地类码
    std::vector<float> hapke;             // [槽][干/湿][901]
    std::vector<float> leafReflectance;   // [槽][光学波段]
    std::vector<float> leafTransmittance;
    std::vector<float> soilBands;         // [槽][光学波段]
    std::vector<float> thermalWavelengths;
    std::vector<PixelGpuStructure> structures;  // 256 个，按地类码（空 = 全部均质）
    std::vector<float> rowTables;               // [槽][覆盖/开阔][401]（LAI 0–20、步长 0.05）
    std::vector<float> urbanClasses;            // [地类][4 + 3·光学波段]：墙/屋顶/街道发射率、保留、屋顶/墙/街道反射率（NaN = 地面）
    std::vector<float> urbanExchanges;          // [槽][35]：视角因子矩阵 25、天空 5、墙面积 4、ok
    std::vector<float> coneData;                // [槽][PX_CONE_STRIDE_FOR(kGpuConeShapes)]：统计锥群缓存（physics/pixel_kernels.h packConeTerrain）
    std::uint32_t opticalBands = 0;
    std::uint32_t kernelMask = 0;               // 需要的管线：bit1 垄行 / 树冠，bit2 城市，bit3 统计锥（均质管线总在）
};

// 一批记录的结果：optical/brightness/surface 为 [波段][记录]，status 每记录一个（见 pixel_imaging.comp）。
struct PixelGpuOutput {
    std::vector<float> optical, brightness, surface;
    std::vector<std::uint32_t> status;
};

class PixelVulkan {
public:
    PixelVulkan();
    ~PixelVulkan();
    PixelVulkan(const PixelVulkan&) = delete;
    PixelVulkan& operator=(const PixelVulkan&) = delete;

    const std::string& deviceName() const;
    // 按 tables.kernelMask 建需要的管线；某个管线编译失败或超时不抛出（kernelAvailable 为 false，对应像元由调用方交 CPU）。
    void setTables(const PixelGpuTables& tables);
    // 管线 0 均质、1 垄行 / 树冠、2 城市、3 统计锥是否可用；不可用时 kernelFailure 给出原因。
    bool kernelAvailable(int kernel) const;
    const std::string& kernelFailure(int kernel) const;
    // urban 为空或与 records 等长（城市像元的附加数据）。
    void render(const std::vector<PixelGpuRecord>& records, const std::vector<PixelGpuUrbanRecord>& urban, PixelGpuOutput& output);

private:
    class Implementation;
    std::unique_ptr<Implementation> m_impl;
};

}  // namespace stream
