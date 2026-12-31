// ==========================================================================
// 文件：mmwave_config.h
// 功能：三维主动毫米波雷达（FMCW 点云）模拟的配置结构（configuration.mmwave）。解析见 ProjectJson::mmwaveConfig，
//   物理与实现见 mmwave_radar.cpp。缺省关闭；配置级能力，当前不在桌面界面显式展示。
// 平台：
//   vehicle  车载：沿路径匀速行驶，按帧率逐帧成像（缺省 77 GHz、离地 0.8 m、10 m/s、10 Hz）；
//   station  固定站（路侧/岸基/塔架）：每个位置一帧；
//   uav      无人机：沿路径飞行，缺省离地 30 m、下视 45°。
// 表面散射：复用三维主动微波（configuration.radar）的同一套算子与键名（histream::mw3d::RadarConfig：土壤 Oh、水面
//   Bragg + Cox–Munk、固体复介电粗糙面、Water Cloud 植被、二面角），surface 中只有一个频率为 frequencyGHz 的波段。
// ==========================================================================

#pragma once

#include "microwave_3d.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace histream::mmwave {

enum class Platform : uint8_t { Vehicle = 0, Station = 1, Uav = 2 };
enum class Polarization : uint8_t { VV = 0, VH = 1, HH = 2 };

struct Config {
    bool enabled{false};
    Platform platform{Platform::Vehicle};
    double frequencyGHz{77.0};
    double bandwidthGHz{1.0};             // 扫频带宽：距离分辨率 c/(2B)（1 GHz → 15 cm）
    Polarization polarization{Polarization::VV};
    double maxRangeM{150.0};
    double fovAzimuthDeg{60.0};           // 方位视场 ±（度）
    double fovElevationDeg{15.0};         // 俯仰视场 ±（度）
    double azimuthResolutionDeg{1.5};     // 方位角分辨率（虚拟阵列）
    double elevationResolutionDeg{3.0};
    double beamwidthAzimuthDeg{-1.0};     // 单程半功率半宽；≤0 = fovAzimuthDeg（视场边缘单程 −3 dB）
    double beamwidthElevationDeg{-1.0};
    double raySpacingDeg{-1.0};           // 射线角间距；≤0 = min(角分辨率)/8
    double transmitPowerDbm{12.0};
    double antennaGainDbi{20.0};          // 收发天线增益（含阵列合成，收发相同）
    double noiseFigureDb{12.0};
    double integrationTimeMs{20.0};       // 相干积累时间（帧内 chirp 总时长），决定处理后噪声功率 kT₀F/T
    double systemLossDb{3.0};
    double pfa{1.0e-6};                   // CA-CFAR 虚警概率（车载雷达常用 1e-6；调大会检出更多地面杂波与噪声点）
    double minSnrDb{10.0};                // 绝对 SNR 门限
    int cfarGuardCells{2};
    int cfarTrainingCells{8};
    int maxDetections{4096};              // 每帧最多点数（按 SNR 取强）
    bool coherent{true};                  // 分辨单元内相干叠加（形成相干斑与闪烁）；false = 功率叠加
    bool thermalNoise{true};              // 加热噪声（随机，按种子可复现）
    bool multipath{true};                 // 镜面二次反射与二面角回波
    int maxLeafHits{64};
    // 传播介质（水平路径，单程比衰减由氧气 + 水汽 + 雾液水 Rayleigh 吸收给出，与三维微波大气同一组算子）
    double airTemperatureK{std::numeric_limits<double>::quiet_NaN()};       // NaN = atmosphere.model 的地面气温
    double airPressureHpa{1013.25};
    double waterVaporDensityGm3{std::numeric_limits<double>::quiet_NaN()};  // NaN = atmosphere.waterVapor / 2 km 标高
    double fogLiquidWaterGm3{0.0};        // 雾液水含量（g m⁻³；浓雾约 0.1–0.5）
    // 平台与轨迹
    std::vector<std::array<double, 2>> path;  // [north, east]（工程坐标，m）；为空按平台缺省
    double heightM{-1.0};                 // 离地高度；≤0 = 平台缺省（车载 0.8、站 1.5、无人机 30）
    double speedMs{-1.0};                 // ≤0 = 平台缺省（车载 10、无人机 8；站不移动）
    double frameRateHz{10.0};
    int maxFrames{20};
    double boresightAzimuthDeg{std::numeric_limits<double>::quiet_NaN()};  // NaN = 沿行进方向（站：正北）
    double mountAzimuthDeg{0.0};          // 安装方位偏置（如侧向雷达 ±90）
    double tiltDeg{std::numeric_limits<double>::quiet_NaN()};              // 俯仰（负 = 下视）；NaN = 车载/站 0、无人机 −45
    uint32_t seed{1};
    bool rangeAzimuthMap{true};           // 每帧写距离–方位 SNR 图（TIFF）
    double originEast{0.0}, originNorth{0.0}, originHeight{0.0};
    int epsg{0};
    std::string fileName{"mmwave"};
    histream::mw3d::RadarConfig surface;  // 表面散射参数（一个波段 = frequencyGHz）
    std::vector<std::string> warnings;
};

// 将站点、无人机和车载平台映射为工程配置名称。
inline const char* platformName(Platform p)
{
    switch (p) {
    case Platform::Station: return "station";
    case Platform::Uav: return "uav";
    default: return "vehicle";
    }
}

// 输出大写极化通道标识，默认采用 VV。
inline const char* polarizationName(Polarization p)
{
    switch (p) {
    case Polarization::VH: return "VH";
    case Polarization::HH: return "HH";
    default: return "VV";
    }
}

}  // namespace histream::mmwave
