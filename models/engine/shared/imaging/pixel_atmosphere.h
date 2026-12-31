// ==========================================================================
// 文件：pixel_atmosphere.h
// 功能：像元引擎（PixelRT / PixelEB）的可选大气传输（MODTRAN LUT）配置与查表。
// 2026-12-15：LUT 读取、缓存与插值改为调用全引擎唯一实现 shared/physics/atmosphere_lut_core.h
//       （与三维引擎 sampleAtmosphereLut 同一份；原先本文件另有一份解析与插值，缺 .csv → .bin 回退与波长范围保护）。
// 用途：
//   - 光学（400–2500 nm）：TOA 表观反射率 = TOC × T_down(sza, 整层) × T_up(vza, 传感器高度)；
//     注意内置 LUT 由 MODTRAN 热发射模式生成，只有直射路径透过率，不含太阳散射程辐射与球面反照率——
//     光学 TOA 是“只计气体吸收与消光衰减”的近似，调用方须在 scene_summary 中标注；
//   - 热红外（3–14 μm，LUT 范围内）：L_toa = L_toc × T_up(vza) + L_path(vza)。
// 健壮优先：LUT 无法打开、model/aerosol 不在表中、波长超出 350–14000 nm 时 sample 返回 ok=false，调用方告警并跳过。
// ==========================================================================

#pragma once

#include "../physics/atmosphere_lut_core.h"

#include <filesystem>
#include <string>

namespace stream {

struct PixelAtmosphereConfig {
    bool enabled = false;
    std::filesystem::path lutFile;
    std::string model = "midlatitude-summer";
    std::string aerosol = "rural";
    double waterVapor = 2.0;          // g cm-2
    double visibility = 23.0;         // km
    double sensorAltitude = 705000.0; // m（缺省卫星；无人机可设如 120 m）
};

struct PixelAtmosphereSample {
    float transmittance = 1.0f;
    float pathRadiance = 0.0f;
    bool ok = false;
};

class PixelAtmosphereLut {
public:
    // 仅在已绑定查找表且表本身有效时允许采样。
    bool valid() const { return m_table && m_table->valid; }
    // 实际打开的文件（.csv 回退到 .bin 时为 .bin），供 scene_summary 记录。
    std::string openedPath() const { return m_table ? m_table->openedPath : std::string(); }
    // 检查当前大气模型与气溶胶组合是否被查找表覆盖。
    bool hasModel(const std::string& model, const std::string& aerosol) const
    {
        return valid() && atmosphere_lut_detail::hasModel(*m_table, model, aerosol);
    }
    // 表的最高高度格点（km），下行整层透过率按它取。
    double topAltitudeKm() const { return valid() ? m_table->altitude.back() : 0.0; }

    // path 按本地代码页窄字符串传给共用实现（与引擎其余文件打开同一约定）。
    bool load(const std::filesystem::path& path)
    {
        m_table = path.empty() ? nullptr : &atmosphere_lut_detail::cached(path.string());
        return valid();
    }

    // 复用三维引擎的 LUT 插值并映射到像元大气样本，表无效时返回默认值。
    PixelAtmosphereSample sample(const std::string& model, const std::string& aerosol, double waterVapor, double visibility,
                                 double altitudeKm, double zenithDeg, double wavelengthNm) const
    {
        PixelAtmosphereSample out;
        if (!valid()) return out;
        const auto s = atmosphere_lut_detail::sample(*m_table, model, aerosol, static_cast<float>(waterVapor),
                                                     static_cast<float>(visibility), static_cast<float>(altitudeKm),
                                                     static_cast<float>(zenithDeg), static_cast<float>(wavelengthNm), &out.ok);
        out.transmittance = s.transmittance;
        out.pathRadiance = s.pathRadiance;
        return out;
    }

private:
    const atmosphere_lut_detail::Table* m_table = nullptr;
};

}  // namespace stream
