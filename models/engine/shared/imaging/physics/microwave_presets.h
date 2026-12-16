// ==========================================================================
// 文件：microwave_presets.h
// 功能：被动微波辐射计与主动微波 SAR 的传感器波段预设（header-only，唯一定义处）。
//   PixelRT / PixelEB（configuration 的 microwave / radar 节）与三维 VoxelRT / VoxelEB /
//   FacetRT / FacetEB（configuration.microwave / configuration.radar）共用：当节内给出
//   "preset" 而没有显式 "bands" 时，按此表展开波段；显式 bands 优先。
//   配置级能力，暂不在界面显式展示（后端先实现，界面以后由开发方决定是否放出）。
// 说明：只收录 0.5–100 GHz（被动）与 0.3–100 GHz（主动）范围内的通道；中心频率取各任务公开标称值。
//   被动通道输出 H/V 亮温，主动通道统一输出 VV / VH / HH 后向散射（与实际任务极化组合无关）。
// ==========================================================================

#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace stream {

struct MicrowavePresetChannel {
    const char* name;
    double frequencyGHz;
};

struct MicrowaveSensorPreset {
    const char* key;
    const char* label;
    std::vector<MicrowavePresetChannel> channels;
};

// 作用：被动微波辐射计波段预设（键名小写，比较时忽略大小写与 -、_、空格）。
inline const std::vector<MicrowaveSensorPreset>& passiveMicrowavePresets()
{
    static const std::vector<MicrowaveSensorPreset> presets{
        {"stream", "STREAM 三锚点（L/C/X：1.41 / 6.925 / 10.65 GHz）", {{"L", 1.41}, {"C", 6.925}, {"X", 10.65}}},
        {"smap", "SMAP 辐射计（L 1.41 GHz）", {{"L", 1.41}}},
        {"smos", "SMOS MIRAS（L 1.4135 GHz）", {{"L", 1.4135}}},
        {"amsr2", "GCOM-W AMSR2（6.925–89 GHz，7 频）",
         {{"C1", 6.925}, {"C2", 7.3}, {"X", 10.65}, {"Ku", 18.7}, {"K", 23.8}, {"Ka", 36.5}, {"W", 89.0}}},
        {"amsre", "Aqua AMSR-E（6.925–89 GHz，6 频）",
         {{"C", 6.925}, {"X", 10.65}, {"Ku", 18.7}, {"K", 23.8}, {"Ka", 36.5}, {"W", 89.0}}},
        {"fy3mwri", "风云三号 MWRI（10.65–89 GHz，5 频）",
         {{"X", 10.65}, {"Ku", 18.7}, {"K", 23.8}, {"Ka", 36.5}, {"W", 89.0}}},
        {"gmi", "GPM GMI（10.65–89 GHz，5 频）",
         {{"X", 10.65}, {"Ku", 18.7}, {"K", 23.8}, {"Ka", 36.64}, {"W", 89.0}}},
        {"ssmis", "DMSP SSMIS（19.35–91.655 GHz，4 频）",
         {{"K19", 19.35}, {"K22", 22.235}, {"Ka", 37.0}, {"W", 91.655}}},
        {"windsat", "WindSat（6.8–37 GHz，5 频）",
         {{"C", 6.8}, {"X", 10.7}, {"Ku", 18.7}, {"K", 23.8}, {"Ka", 37.0}}},
        {"cimr", "CIMR（L–Ka，5 频）",
         {{"L", 1.4135}, {"C", 6.925}, {"X", 10.65}, {"Ku", 18.7}, {"Ka", 36.5}}},
    };
    return presets;
}

// 作用：主动微波 SAR 波段预设。
inline const std::vector<MicrowaveSensorPreset>& radarPresets()
{
    static const std::vector<MicrowaveSensorPreset> presets{
        {"sentinel1", "Sentinel-1 C-SAR（C 5.405 GHz）", {{"C", 5.405}}},
        {"gf3", "高分三号（C 5.4 GHz）", {{"C", 5.4}}},
        {"radarsat2", "RADARSAT-2（C 5.405 GHz）", {{"C", 5.405}}},
        {"rcm", "RADARSAT Constellation（C 5.405 GHz）", {{"C", 5.405}}},
        {"alos2", "ALOS-2 PALSAR-2（L 1.2575 GHz）", {{"L", 1.2575}}},
        {"lutan1", "陆探一号（L 1.26 GHz）", {{"L", 1.26}}},
        {"nisar", "NISAR（L 1.257 GHz + S 3.2 GHz）", {{"L", 1.257}, {"S", 3.2}}},
        {"terrasarx", "TerraSAR-X / TanDEM-X（X 9.65 GHz）", {{"X", 9.65}}},
        {"cosmoskymed", "COSMO-SkyMed（X 9.6 GHz）", {{"X", 9.6}}},
        {"iceye", "ICEYE（X 9.65 GHz）", {{"X", 9.65}}},
        {"biomass", "BIOMASS（P 0.435 GHz）", {{"P", 0.435}}},
        {"smapradar", "SMAP 雷达（L 1.26 GHz）", {{"L", 1.26}}},
        {"multiband", "多频（P/L/S/C/X/Ku/Ka）",
         {{"P", 0.435}, {"L", 1.26}, {"S", 3.2}, {"C", 5.405}, {"X", 9.65}, {"Ku", 13.575}, {"Ka", 35.75}}},
    };
    return presets;
}

// 作用：规范化预设键：小写，去掉 -、_、空格、点（如 "Sentinel-1" → "sentinel1"，"FY3_MWRI" → "fy3mwri"）。
inline std::string normalizeMicrowavePresetKey(const std::string& key)
{
    std::string out;
    out.reserve(key.size());
    for (unsigned char c : key) {
        if (c == '-' || c == '_' || c == ' ' || c == '.') continue;
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

// 作用：在给定预设表中查找；找不到返回 nullptr。
inline const MicrowaveSensorPreset* findMicrowavePreset(const std::vector<MicrowaveSensorPreset>& table,
                                                        const std::string& key)
{
    const std::string want = normalizeMicrowavePresetKey(key);
    for (const auto& p : table)
        if (normalizeMicrowavePresetKey(p.key) == want) return &p;
    return nullptr;
}

// 作用：可读的预设键列表（用于告警文本）。
inline std::string microwavePresetKeyList(const std::vector<MicrowaveSensorPreset>& table)
{
    std::string out;
    for (const auto& p : table) {
        if (!out.empty()) out += ", ";
        out += p.key;
    }
    return out;
}

}  // namespace stream
