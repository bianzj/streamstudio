// ==========================================================================
// 文件：atmosphere_lut.h
// 功能：大气查找表（LUT）读取、插值与传感器处大气校正（透过率 + 程辐射），以及天空像元的
//       经验/LUT 输出值；仅头文件，全部 inline。
// 主要模块：
//   1. AtmosphereCorrection：单个波长上的校正结果（透过率 T、程辐射 L_path）
//   2. atmosphere_lut_detail：LUT 文本解析（load）、按路径缓存（cached）、轴括号查找（bracket）、
//      光谱线性插值（spectralSample）、轴权重（axisWeight）
//   3. sampleAtmosphereLut：对 水汽/能见度/传感器高度/视天顶角 四轴做 16 角点多线性插值
//   4. atmosphereCorrectRadiance / atmosphereCorrectOutputValue：value*T + L_path 校正
//   5. atmospherePlanckRadiance / atmosphereInversePlanckTemperature：普朗克函数及其反函数
//   6. atmosphereSkyPixelZenith / atmosphereSkyOutputValue：传感器视场内天空像元的天顶角与输出值
// 数据流：AtmosphereXml（structs.h，来自工程 XML 的 atmosphere 节点）+ 波长/传感器高度/视天顶角
//       → sampleAtmosphereLut → 乘以 T、加 L_path → 写回输出图像值。
// 约定：波长对外按 nm；传入值 <=50 视为 μm 并乘 1000 转 nm（兼容旧调用）；LUT 有效范围 350–14000 nm。
//       传感器高度 LUT 内为 km（接口 atmosphereCorrectRadiance 等传入 m，内部 /1000）；
//       视天顶角单位度，取绝对值；能见度 km；程辐射单位 W m^-2 sr^-1 um^-1；
//       Planck 辐亮度 c1/c2 常量对应波长 μm，温度 K。
// LUT 文件格式：逗号/空白分隔的文本行；v2 以 atmosphere_model 开头行标识，列为
//       model aerosol waterVapor visibility altitude zenith wavelength transmittance pathRadiance；
//       v1（无该表头）列为 visibility altitude zenith wavelength transmittance pathRadiance，
//       model/aerosol/waterVapor 取缺省 midlatitude-summer / rural / 2.0。
// 注意：LUT 无法打开或为空时一律返回“无校正”（T=1、L_path=0）并保持输出不变。
// ==========================================================================

#ifndef FIELD_ATMOSPHERE_LUT_H
#define FIELD_ATMOSPHERE_LUT_H

#include "../histream/structs.h"
#include "atmosphere_lut_core.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// 2026-12-15：LUT 读取、缓存与插值（AtmosphereCorrection、atmosphere_lut_detail::*）只在 atmosphere_lut_core.h
// 一份，像元引擎（imaging/pixel_atmosphere.h）调用同一实现。轴外处理（低于 1 km 归向无大气、天顶角 > 60° 按大气质量外推）见该文件。

// 作用：从 LUT 取指定波长/传感器高度/视天顶角下的大气透过率与程辐射。
// 输入：settings（启用开关、model、aerosol、水汽、能见度、LUT 路径）；波长 nm；传感器高度 km；视天顶角度（取绝对值）。
// 输出：T ∈ [0,1]、L_path ≥ 0；未启用 / 波长不在 350–14000 nm / LUT 不可用 / model 或 aerosol 不在表中时
//       返回缺省（T=1, L_path=0）。
inline AtmosphereCorrection sampleAtmosphereLut(const AtmosphereXml& settings,
                                                float wavelengthNanometers,
                                                float sensorAltitudeKilometers,
                                                float viewZenithDegrees)
{
    if (!settings.enabled || settings.lutFile.empty()) return {};
    const auto& table = atmosphere_lut_detail::cached(settings.lutFile);
    return atmosphere_lut_detail::sample(table, settings.model, settings.aerosol, settings.waterVapor, settings.visibility,
                                         sensorAltitudeKilometers, viewZenithDegrees, wavelengthNanometers);
}

// 作用：对一个辐亮度值做大气校正：value * T + L_path。
// 输入：value（与 LUT 程辐射同单位的辐亮度）、波长（nm；<=50 视为 μm）、传感器高度（m）、
//       视天顶角（度）。value 为 0 或非有限值时原样返回。
inline float atmosphereCorrectRadiance(float value, const AtmosphereXml& settings,
                                       float wavelengthNanometers,
                                       float sensorAltitudeMeters,
                                       float viewZenithDegrees)
{
    // DEFERRED[低] 物理: value==0 时直接返回 0，未加程辐射；真实的零地表辐亮度在传感器处仍应有路径辐射，导致暗像元与相邻像元不连续；理由：让 0 值也做 value*T+L_path 属物理语义变更，明确禁止本轮修改。
    if (!settings.enabled || value == 0.0f || !std::isfinite(value)) return value;
    const float normalizedWavelength = wavelengthNanometers > 0.0f && wavelengthNanometers <= 50.0f
        ? wavelengthNanometers * 1000.0f : wavelengthNanometers;
    const auto correction = sampleAtmosphereLut(settings, normalizedWavelength,
        std::max(0.0f, sensorAltitudeMeters) / 1000.0f, viewZenithDegrees);
    return value * correction.transmittance + correction.pathRadiance;
}

// 作用：普朗克黑体光谱辐亮度，单位 W m^-2 sr^-1 um^-1。
// 说明：波长 >50 视为 nm 转 μm，<=50 视为已是 μm；c1=2hc^2 (W μm^4 m^-2 sr^-1)，
//       c2=hc/k (μm K)；波长下限 1e-6 μm，温度下限 1 K 防止除零；用 expm1 提高小指数时精度。
inline float atmospherePlanckRadiance(float wavelengthNanometers, float temperatureKelvin)
{
    constexpr double c1 = 1.19104297239718841e8;   // CODATA 2018 (2026-11-28, same as STREAM brightness.h)
    constexpr double c2 = 14387.768775039338;
    const double wavelengthMicrometers = wavelengthNanometers > 50.0f
        ? static_cast<double>(wavelengthNanometers) / 1000.0
        : static_cast<double>(wavelengthNanometers);
    const double wavelength = std::max(1.0e-6, wavelengthMicrometers);
    const double temperature = std::max(1.0, static_cast<double>(temperatureKelvin));
    return static_cast<float>(c1 /
        (std::pow(wavelength, 5.0) * std::expm1(c2 / (temperature * wavelength))));
}

// 作用：Planck 反函数，由光谱辐亮度求亮温（K）。
// 说明：radiance 非正或非有限时返回 0；波长单位约定同 atmospherePlanckRadiance。
inline float atmosphereInversePlanckTemperature(float wavelengthNanometers, float radiance)
{
    if (!std::isfinite(radiance) || radiance <= 0.0f) return 0.0f;
    constexpr double c1 = 1.19104297239718841e8;
    constexpr double c2 = 14387.768775039338;
    const double wavelengthMicrometers = wavelengthNanometers > 50.0f
        ? static_cast<double>(wavelengthNanometers) / 1000.0
        : static_cast<double>(wavelengthNanometers);
    const double wavelength = std::max(1.0e-6, wavelengthMicrometers);
    const double denominator = std::log1p(c1 /
        (static_cast<double>(radiance) * std::pow(wavelength, 5.0)));
    return denominator > 0.0
        ? static_cast<float>(c2 / (wavelength * denominator)) : 0.0f;
}

// 作用：计算透视相机像素对应射线的天顶角，判断该像素是否看到天空。
// 输入：像素坐标（pixelY 向下）、图像宽高、垂直视场角（度，限幅到 [0.1,120]）、
//       相机视天顶角/方位角（度）。
// 输出：返回 true 且写 skyZenithDegrees（射线与 +Y 的夹角，度）；射线不朝上（ray.y<=0）时返回 false。
// 坐标：世界 +Y 向上；cameraOut 为从目标指向相机的单位向量，相机朝向 forward = -cameraOut。
inline bool atmosphereSkyPixelZenith(int pixelX, int pixelY,
                                     int width, int height,
                                     float verticalFovDegrees,
                                     float viewZenithDegrees,
                                     float viewAzimuthDegrees,
                                     float& skyZenithDegrees)
{
    if (width <= 0 || height <= 0) return false;
    constexpr float pi = 3.14159265358979323846f;
    const float zenith = viewZenithDegrees * pi / 180.0f;
    const float azimuth = viewAzimuthDegrees * pi / 180.0f;
    glm::vec3 cameraOut{
        std::sin(zenith) * std::cos(azimuth),
        std::cos(zenith),
        std::sin(zenith) * std::sin(azimuth)};
    const glm::vec3 forward = -glm::normalize(cameraOut);
    const glm::vec3 worldUp{0.0f, 1.0f, 0.0f};
    // 步骤 1：构造相机基（forward/right/up）；up 取世界 +Y 在垂直于 forward 平面上的投影，
    //         相机正对天顶/天底（投影退化）时改用 +X 方向代替。
    glm::vec3 up = worldUp - glm::dot(worldUp, forward) * forward;
    if (glm::dot(up, up) < 1.0e-12f) {
        const glm::vec3 north{1.0f, 0.0f, 0.0f};
        up = north - glm::dot(north, forward) * forward;
    }
    up = glm::normalize(up);
    glm::vec3 right = glm::cross(forward, up);
    right = glm::dot(right, right) < 1.0e-12f
        ? glm::vec3{0.0f, 0.0f, 1.0f} : glm::normalize(right);
    up = glm::normalize(glm::cross(right, forward));

    // 步骤 2：像素中心 → 归一化屏幕坐标（NDC×tan(fov/2)，水平方向乘宽高比），
    //         合成世界空间射线并取其 y 分量得到天顶角。
    const float tanHalfVertical = std::tan(std::clamp(
        verticalFovDegrees, 0.1f, 120.0f) * 0.5f * pi / 180.0f);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float screenX = (2.0f * (static_cast<float>(pixelX) + 0.5f) /
                           static_cast<float>(width) - 1.0f) *
                          tanHalfVertical * aspect;
    const float screenY = (1.0f - 2.0f * (static_cast<float>(pixelY) + 0.5f) /
                           static_cast<float>(height)) * tanHalfVertical;
    const glm::vec3 ray = glm::normalize(forward + right * screenX + up * screenY);
    if (!(ray.y > 0.0f)) return false;
    skyZenithDegrees = std::acos(std::clamp(ray.y, 0.0f, 1.0f)) * 180.0f / pi;
    return true;
}

// 作用：天空像元（射线不与地物相交）的输出值。
// 输入：settings、波长（nm）、传感器高度（m）、天空天顶角（度）、是否输出亮温、天空温度（K，缺省 250）。
// 输出：短波（<=2500 nm）返回表观反射率（限幅 [0.002, 0.85]）；
//       热红外返回天空辐亮度或亮温。
// 短波用查表或经验透过率估算反射率；热红外优先取正的 LUT 程辐射，否则用可选方向修正的天空黑体辐射。
inline float atmosphereSkyOutputValue(const AtmosphereXml& settings,
                                      float wavelengthNanometers,
                                      float sensorAltitudeMeters,
                                      float skyZenithDegrees,
                                      bool temperatureOutput,
                                      float skyTemperatureKelvin = 250.0f,
                                      int skyAngularModel = 0,
                                      float airTemperatureKelvin = -1.0f)
{
    const float wavelength = wavelengthNanometers > 0.0f && wavelengthNanometers <= 50.0f
        ? wavelengthNanometers * 1000.0f : wavelengthNanometers;
    const auto correction = sampleAtmosphereLut(
        settings, wavelength, std::max(0.0f, sensorAltitudeMeters) / 1000.0f,
        skyZenithDegrees);
    if (wavelength <= 2500.0f) {
        const float clampedWavelength = std::clamp(wavelength, 350.0f, 2500.0f);
        const float zenith = std::clamp(skyZenithDegrees, 0.0f, 89.5f) *
                              3.14159265358979323846f / 180.0f;
        const float cosineZenith = std::max(0.12f, std::cos(zenith));
        const float airMass = 1.0f / cosineZenith;
        const float aerosol = std::clamp(23.0f / std::max(1.0f, settings.visibility),
                                         0.4f, 2.3f);
        const float spectralWeight = std::clamp(
            std::pow(550.0f / clampedWavelength, 1.8f), 0.06f, 2.0f);
        // 未启用 LUT 时用经验透过率：波长项 (550/λ)^1.8 与气溶胶项（随能见度），乘大气质量（1/cosθ，cosθ 下限 0.12）。
        const float empiricalTransmittance = std::exp(
            -(0.10f * spectralWeight + 0.025f * aerosol) * airMass);
        const float transmittance = settings.enabled
            ? correction.transmittance : empiricalTransmittance;
        const float horizonBoost = 1.0f + 0.55f * (1.0f - cosineZenith);
        const float apparentReflectance =
            (1.0f - transmittance) * 0.55f * spectralWeight * horizonBoost +
            0.008f * aerosol * horizonBoost;
        return std::clamp(apparentReflectance, 0.002f, 0.85f);
    }

    // 热红外：优先使用 LUT 程辐射；LUT 不可用或为 0 时用各向同性天空。
    float radiance = settings.enabled ? correction.pathRadiance : 0.0f;
    if (!(radiance > 0.0f)) {
        // 2026-12-08 公式统一（规范 §1.11）：删除经验方向天空（天顶发射率 0.72、按 cosθ 插值到地平线黑体），
        // 改为各向同性 Planck(T_sky)。T_sky 由调用方给出：有气象的 EB 为 (L↓/σ)^¼（与能量平衡同一 L↓），
        // RT 模式为工程 skyTemperature。2026-12-08 参数统一：T_sky 限幅 100–400 K。
        const float skyKelvin = std::clamp(skyTemperatureKelvin, 100.0f, 400.0f);
        radiance = atmospherePlanckRadiance(wavelength, skyKelvin);
        // 2026-12-09 方法选项（决定 #5）：skyAngularModel = angular 时按天顶角分配，因子 = L(θ)/(L↓/π)
        // （共用库 skyAngularRadiance，Unsworth & Monteith 1975，半球积分归一到 L↓ = σT_sky⁴）；isotropic 不变。
        if (skyAngularModel == static_cast<int>(stream::unified::SkyAngularModel::angular)) {
            const double longwave = stream::unified::skyLongwave(double(skyKelvin));
            const double cosine = std::cos(double(std::clamp(skyZenithDegrees, 0.0f, 90.0f)) * 3.14159265358979323846 / 180.0);
            radiance *= static_cast<float>(stream::unified::skyAngularRadiance(
                longwave, cosine, stream::unified::SkyAngularModel::angular, double(airTemperatureKelvin)) /
                (longwave / stream::unified::kPi));
        }
    }
    return temperatureOutput
        ? atmosphereInversePlanckTemperature(wavelength, radiance) : radiance;
}

// 作用：用已取好的校正量 correction（同一波长、几何）对输出值做大气校正，三种情形同下面的
//   atmosphereCorrectOutputValue（短波只乘 T；热红外辐亮度 value*T + L_path；亮温先转辐亮度再反演）。
//   value 为 0 或非有限值时原样返回。逐像元调用时先 sampleAtmosphereLut 一次再调本函数，避免每像元查表
//   （2026-12-11，面元成像迁入引擎；atmosphereCorrectOutputValue 也改为调用本函数，公式只有一份）。
inline float atmosphereApplyCorrection(float value, const AtmosphereCorrection& correction,
                                       float wavelengthNanometers, bool temperatureOutput)
{
    if (value == 0.0f || !std::isfinite(value)) return value;
    const float normalizedWavelength = wavelengthNanometers > 0.0f && wavelengthNanometers <= 50.0f
        ? wavelengthNanometers * 1000.0f : wavelengthNanometers;
    // Shortwave outputs are dimensionless reflection factors. The current
    // relative illumination model provides no absolute spectral irradiance
    // with which to normalize LUT path radiance (W m^-2 sr^-1 um^-1).
    // Apply path attenuation only; never add radiance to a reflection factor.
    if (normalizedWavelength <= 2500.0f) return value * correction.transmittance;
    if (!temperatureOutput) return value * correction.transmittance + correction.pathRadiance;
    const float radiance = atmospherePlanckRadiance(normalizedWavelength, value);
    if (radiance == 0.0f || !std::isfinite(radiance)) return atmosphereInversePlanckTemperature(normalizedWavelength, radiance);
    return atmosphereInversePlanckTemperature(normalizedWavelength,
        radiance * correction.transmittance + correction.pathRadiance);
}

// 作用：对输出图像值做大气校正（按输出类型分三种情形）。
//   - 短波（<=2500 nm）：反射因子只乘 T，不加程辐射（见 atmosphereApplyCorrection）；
//   - 热红外辐亮度：value*T + L_path；
//   - 热红外亮温：先 Planck 转辐亮度，校正后再反演回亮温。
// 未启用或 value 为 0/非有限值时原样返回。
inline float atmosphereCorrectOutputValue(float value, const AtmosphereXml& settings,
                                          float wavelengthNanometers,
                                          float sensorAltitudeMeters,
                                          float viewZenithDegrees,
                                          bool temperatureOutput)
{
    if (!settings.enabled || value == 0.0f || !std::isfinite(value)) return value;
    const float normalizedWavelength = wavelengthNanometers > 0.0f && wavelengthNanometers <= 50.0f
        ? wavelengthNanometers * 1000.0f : wavelengthNanometers;
    const auto correction = sampleAtmosphereLut(settings, normalizedWavelength,
        std::max(0.0f, sensorAltitudeMeters) / 1000.0f, viewZenithDegrees);
    return atmosphereApplyCorrection(value, correction, normalizedWavelength, temperatureOutput);
}

#endif // FIELD_ATMOSPHERE_LUT_H
