// ==========================================================================
// 文件：microwave_atmosphere.h
// 功能：微波（被动亮温 0.5–100 GHz、主动 0.3–100 GHz）晴空/云大气辐射传输，header-only；
//   像元（PixelRT / PixelEB）与三维（VoxelRT / VoxelEB / FacetRT / FacetEB）共用（配置级能力，不在界面显式展示）。
// 物理链路（Ulaby & Long 2014 第 8 章；Ulaby, Moore & Fung 1981 第 5 章）：
//   1. 剖面：模式大气（与光学 atmosphere.model 同名：midlatitude-summer / midlatitude-winter / tropical）
//      近地面气温 + 对流层递减率 + 对流层顶等温 + 平流层增温；静力学气压；水汽密度按 2 km 标高指数递减，
//      柱总量 = atmosphere.waterVapor（g cm⁻²，与光学 TOA 同一值）；可选云液水路径均匀分布在云底–云顶之间；
//   2. 吸收：水汽 22.235 GHz 线 + 连续吸收、氧气 60 GHz 复合线（单线 Van Vleck–Weisskopf 近似）、
//      云液水 Rayleigh 吸收（共用 waterDielectric 纯水介电）；不含降雨散射；
//   3. 辐射传输（平面平行、无散射）：沿天顶角 θ 积分得到地表→传感器透过率 Γ(θ)、上行大气亮温 T_up(θ)
//      （只积分到传感器高度，机载/无人机可低于大气顶）、下行天空亮温 T_dn(θ)（全大气 + 2.725 K 宇宙背景）；
//   4. 被动 TOA：T_B,toa = T_up + Γ·[T_B,toc + γ²·(1 − e_p)·T_dn]（γ 为单程植被透过率，水体 γ = 1）；
//      主动 TOA：σ⁰_toa = Γ²·σ⁰（双程衰减）。
// 健壮优先：任意输入越界一律限幅，未知模式回退 midlatitude-summer（调用方写 warning），从不抛异常。
// 为效率按 0–87°（步长 0.5°）预制每波段查找表，逐像元/逐射线线性插值。
// ==========================================================================

#pragma once

#include "microwave.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

namespace stream {

constexpr double kCosmicBackgroundK = 2.725;
constexpr double kMicrowaveAtmosphereTopKm = 60.0;
constexpr double kWaterVaporScaleHeightKm = 2.0;
constexpr double kNeperPerDb = 1.0 / 4.342944819032518;  // 1 dB = 0.2303 Np
constexpr double kDefaultCloudBaseKm = 1.0;               // 云底/云顶（距地面 km）
constexpr double kDefaultCloudTopKm = 2.0;

// 微波大气配置（与光学 atmosphere 节共用 enabled / model / waterVapor / sensorAltitude 的取值）。
struct MicrowaveAtmosphereConfig {
    bool enabled = false;
    std::string model = "midlatitude-summer";
    double waterVapor = 2.0;                                                   // g cm⁻²（柱总水汽）
    double surfaceTemperatureK = std::numeric_limits<double>::quiet_NaN();     // NaN = 模式缺省
    double surfacePressureHpa = std::numeric_limits<double>::quiet_NaN();      // NaN = 按地面高程的标准气压
    double cloudLiquidWater = 0.0;                                             // kg m⁻²（= mm）
    double cloudBaseKm = kDefaultCloudBaseKm;
    double cloudTopKm = kDefaultCloudTopKm;
    double surfaceAltitudeM = 0.0;                                             // 地面海拔
    double sensorAltitudeM = 705000.0;                                         // 传感器海拔（> 60 km 视为大气顶外）
};

struct MicrowaveStandardAtmosphere {
    double surfaceTemperatureK;  // 海平面气温
    double tropopauseKm;         // 对流层顶高度（海拔）
    double tropopauseK;          // 对流层顶气温
};

// 作用：模式大气参数（AFGL 典型值）；未知模式返回 midlatitude-summer 并置 known=false。
inline MicrowaveStandardAtmosphere microwaveStandardAtmosphere(const std::string& model, bool* known = nullptr)
{
    if (known) *known = true;
    if (model == "tropical") return {299.7, 17.0, 195.0};
    if (model == "midlatitude-winter") return {272.2, 10.0, 218.0};
    if (model != "midlatitude-summer" && known) *known = false;
    return {294.2, 13.0, 216.0};
}

// 作用：水汽吸收系数（Np km⁻¹）：22.235 GHz 谱线 + 连续吸收（Ulaby, Moore & Fung 1981 式 5.21–5.22）。
// 输入：f GHz，p hPa，T K，ρ_v g m⁻³。
inline double microwaveWaterVaporAbsorption(double f, double p, double t, double rhoV)
{
    if (!(rhoV > 0.0) || !(p > 0.0) || !(t > 0.0)) return 0.0;
    const double th = 300.0 / t;
    const double gamma1 = 2.85 * (p / 1013.0) * std::pow(th, 0.626) * (1.0 + 0.018 * rhoV * t / p);
    const double d = 494.4 - f * f;  // 22.235² = 494.4
    const double line = th * std::exp(-644.0 / t) / (d * d + 4.0 * f * f * gamma1 * gamma1);
    const double db = 2.0 * f * f * rhoV * std::pow(th, 1.5) * gamma1 * (line + 1.2e-6);
    return std::max(0.0, db * kNeperPerDb);
}

// 作用：氧气吸收系数（Np km⁻¹）：60 GHz 复合线单线近似 + 非共振项（Ulaby, Moore & Fung 1981 式 5.23–5.25）。
inline double microwaveOxygenAbsorption(double f, double p, double t)
{
    if (!(p > 0.0) || !(t > 0.0)) return 0.0;
    const double th = 300.0 / t;
    double gamma0 = 0.59;
    if (p < 25.0) gamma0 = 1.18;
    else if (p < 333.0) gamma0 = 0.59 * (1.0 + 3.1e-3 * (333.0 - p));
    const double gamma = gamma0 * (p / 1013.0) * std::pow(th, 0.85);
    const double g2 = gamma * gamma;
    const double db = 1.1e-2 * f * f * (p / 1013.0) * th * th * gamma *
                      (1.0 / ((f - 60.0) * (f - 60.0) + g2) + 1.0 / (f * f + g2));
    return std::max(0.0, db * kNeperPerDb);
}

// 作用：云液水 Rayleigh 吸收系数（Np km⁻¹）：κ = (6π/λ)·Im(K)·m_v/ρ_w，K = (ε − 1)/(ε + 2)，
// ε 为纯水介电（waterDielectric，盐度 0）；m_v 为云液水含量 g m⁻³。
inline double microwaveCloudAbsorption(double f, double t, double lwcGm3)
{
    if (!(lwcGm3 > 0.0)) return 0.0;
    const std::complex<double> eps = waterDielectric(f, t, 0.0);
    const std::complex<double> k = (eps - 1.0) / (eps + 2.0);
    const double lambdaM = 0.299792458 / f;              // c / f，f 单位 GHz
    const double perM = (6.0 * kPi / lambdaM) * std::max(0.0, k.imag()) * (lwcGm3 * 1.0e-6);  // ρ_w = 10⁶ g m⁻³
    return perM * 1000.0;
}

// 透过率与大气亮温（单一天顶角）。
struct MicrowaveAtmosphereSample {
    double transmittance = 1.0;  // Γ：地面→传感器
    double upwellingK = 0.0;     // T_up：地面→传感器之间的大气上行亮温
    double downwellingK = 0.0;   // T_dn：到达地面的下行天空亮温（含宇宙背景）
};

// 单波段大气：分层光学厚度（天顶方向）与层温，按天顶角预制查找表。
class MicrowaveAtmosphereBand {
public:
    MicrowaveAtmosphereBand() = default;

    // 按波段和大气剖面预计算各层吸收及角度查找表。
    MicrowaveAtmosphereBand(const MicrowaveAtmosphereConfig& cfg, double frequencyGHz)
    {
        build(cfg, frequencyGHz);
    }

    // 判断该波段的大气传输参数是否构建成功。
    bool valid() const { return m_valid; }
    // 返回竖直路径上的整层光学厚度。
    double zenithOpticalDepth() const { return m_tauSensor; }

    // 作用：天顶角 θ（度）处的 Γ、T_up、T_dn（查找表线性插值；θ 限幅 [0, 87°]）。
    MicrowaveAtmosphereSample at(double zenithDeg) const
    {
        if (!m_valid || m_lut.empty()) return {};
        const double z = std::clamp(std::isfinite(zenithDeg) ? std::abs(zenithDeg) : 0.0, 0.0, kLutMaxDeg);
        const double pos = z / kLutStepDeg;
        const std::size_t i0 = std::min(static_cast<std::size_t>(pos), m_lut.size() - 1);
        const std::size_t i1 = std::min(i0 + 1, m_lut.size() - 1);
        const double w = std::clamp(pos - static_cast<double>(i0), 0.0, 1.0);
        const auto& a = m_lut[i0];
        const auto& b = m_lut[i1];
        return {a.transmittance + (b.transmittance - a.transmittance) * w,
                a.upwellingK + (b.upwellingK - a.upwellingK) * w,
                a.downwellingK + (b.downwellingK - a.downwellingK) * w};
    }

    // 作用：精确（非查表）求值，供查找表构建与数值检验使用。
    MicrowaveAtmosphereSample evaluate(double zenithDeg) const
    {
        MicrowaveAtmosphereSample out;
        if (!m_valid) return out;
        const double mu = std::max(std::cos(std::clamp(zenithDeg, 0.0, kLutMaxDeg) * (kPi / 180.0)), 1.0e-3);
        const std::size_t n = m_dtau.size();
        // 上行：自上而下累计传感器以下各层的透过率。
        double above = 0.0;
        for (std::size_t k = n; k-- > 0;) {
            const double dt = m_dtau[k] * m_sensorFraction[k];
            if (!(dt > 0.0)) continue;
            out.upwellingK += m_temp[k] * (1.0 - std::exp(-dt / mu)) * std::exp(-above / mu);
            above += dt;
        }
        out.transmittance = std::exp(-above / mu);
        // 下行：自下而上累计（全大气）+ 宇宙背景。
        double below = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            out.downwellingK += m_temp[k] * (1.0 - std::exp(-m_dtau[k] / mu)) * std::exp(-below / mu);
            below += m_dtau[k];
        }
        out.downwellingK += kCosmicBackgroundK * std::exp(-below / mu);
        return out;
    }

private:
    static constexpr double kLutStepDeg = 0.5;
    static constexpr double kLutMaxDeg = 87.0;

    // 累加各层光学厚度并预计算不同天顶角的亮温和透过率。
    void build(const MicrowaveAtmosphereConfig& cfg, double f)
    {
        m_valid = false;
        m_dtau.clear(); m_temp.clear(); m_sensorFraction.clear(); m_lut.clear();
        if (!std::isfinite(f) || f <= 0.0) return;
        const auto std0 = microwaveStandardAtmosphere(cfg.model);
        const double zs = std::clamp(std::isfinite(cfg.surfaceAltitudeM) ? cfg.surfaceAltitudeM : 0.0, -500.0, 8000.0) * 1.0e-3;
        const double zSensor = std::isfinite(cfg.sensorAltitudeM) ? cfg.sensorAltitudeM * 1.0e-3 : 1.0e6;
        const double lapse = (std0.surfaceTemperatureK - std0.tropopauseK) / std0.tropopauseKm;  // K km⁻¹（海平面起算）
        const double t0 = std::isfinite(cfg.surfaceTemperatureK)
            ? std::clamp(cfg.surfaceTemperatureK, 180.0, 340.0)
            : std0.surfaceTemperatureK - lapse * zs;
        const double ztp = std::max(std0.tropopauseKm, zs + 1.0);
        const auto temperatureAt = [&](double z) {
            const double ttp = std::max(t0 - lapse * (ztp - zs), 180.0);
            if (z <= ztp) return std::max(t0 - lapse * (z - zs), 180.0);
            if (z <= 20.0) return ttp;
            if (z <= 32.0) return ttp + 1.0 * (z - 20.0);
            return std::min(ttp + 12.0 + 2.8 * (z - 32.0), 270.0);
        };
        double p = std::isfinite(cfg.surfacePressureHpa)
            ? std::clamp(cfg.surfacePressureHpa, 300.0, 1100.0)
            : 1013.25 * std::pow(std::max(1.0 - 2.25577e-5 * zs * 1000.0, 0.1), 5.25588);
        const double w = std::clamp(std::isfinite(cfg.waterVapor) ? cfg.waterVapor : 0.0, 0.0, 10.0);
        const double rhoV0 = w * 1.0e4 / (kWaterVaporScaleHeightKm * 1000.0);  // g m⁻³（柱总量 × 10⁴ g m⁻² / 标高）
        const double lwp = std::clamp(std::isfinite(cfg.cloudLiquidWater) ? cfg.cloudLiquidWater : 0.0, 0.0, 10.0);
        const double cb = std::clamp(std::isfinite(cfg.cloudBaseKm) ? cfg.cloudBaseKm : kDefaultCloudBaseKm, 0.0, 15.0);
        const double ct = std::clamp(std::isfinite(cfg.cloudTopKm) ? cfg.cloudTopKm : kDefaultCloudTopKm, cb + 0.05, 16.0);
        const double lwc = lwp > 0.0 ? lwp * 1000.0 / ((ct - cb) * 1000.0) : 0.0;  // g m⁻³

        constexpr double g = 9.80665, rd = 287.05;
        double z = zs;
        while (z < kMicrowaveAtmosphereTopKm - 1.0e-9) {
            const double rel = z - zs;
            const double dz = rel < 2.0 ? 0.1 : (z < 12.0 ? 0.25 : (z < 30.0 ? 1.0 : 3.0));
            const double zTop = std::min(z + dz, kMicrowaveAtmosphereTopKm);
            const double h = zTop - z;
            const double zm = 0.5 * (z + zTop);
            const double tm = temperatureAt(zm);
            const double pTop = p * std::exp(-g * h * 1000.0 / (rd * tm));
            const double pm = std::sqrt(p * pTop);
            const double rhoV = rhoV0 * std::exp(-(zm - zs) / kWaterVaporScaleHeightKm);
            const double relM = zm - zs;
            const double cloud = (relM >= cb && relM <= ct) ? lwc : 0.0;
            const double kappa = microwaveWaterVaporAbsorption(f, pm, tm, rhoV) +
                                 microwaveOxygenAbsorption(f, pm, tm) +
                                 microwaveCloudAbsorption(f, tm, cloud);
            m_dtau.push_back(kappa * h);
            m_temp.push_back(tm);
            m_sensorFraction.push_back(std::clamp((zSensor - z) / h, 0.0, 1.0));
            p = pTop;
            z = zTop;
        }
        m_tauSensor = 0.0;
        for (std::size_t k = 0; k < m_dtau.size(); ++k) m_tauSensor += m_dtau[k] * m_sensorFraction[k];
        m_valid = !m_dtau.empty();
        if (!m_valid) return;
        const std::size_t count = static_cast<std::size_t>(std::lround(kLutMaxDeg / kLutStepDeg)) + 1U;
        m_lut.reserve(count);
        for (std::size_t i = 0; i < count; ++i) m_lut.push_back(evaluate(static_cast<double>(i) * kLutStepDeg));
    }

    bool m_valid = false;
    double m_tauSensor = 0.0;
    std::vector<double> m_dtau, m_temp, m_sensorFraction;
    std::vector<MicrowaveAtmosphereSample> m_lut;
};

// 作用：被动微波大气顶亮温：T_up + Γ·[T_B,toc + γ²·(1 − e_p)·T_dn]。
inline double microwaveToaBrightness(double tbToc, double emissivity, double canopyTransmissivity,
                                     const MicrowaveAtmosphereSample& atm)
{
    if (!std::isfinite(tbToc)) return std::numeric_limits<double>::quiet_NaN();
    const double g = std::isfinite(canopyTransmissivity) ? std::clamp(canopyTransmissivity, 0.0, 1.0) : 1.0;
    const double r = std::isfinite(emissivity) ? std::clamp(1.0 - emissivity, 0.0, 1.0) : 0.0;
    return atm.upwellingK + atm.transmittance * (tbToc + g * g * r * atm.downwellingK);
}

// 作用：为一组频率构建大气查找表（未启用时返回空）。
inline std::vector<MicrowaveAtmosphereBand> buildMicrowaveAtmosphere(const MicrowaveAtmosphereConfig& cfg,
                                                                     const std::vector<double>& frequenciesGHz)
{
    std::vector<MicrowaveAtmosphereBand> out;
    if (!cfg.enabled) return out;
    out.reserve(frequenciesGHz.size());
    for (double f : frequenciesGHz) out.emplace_back(cfg, f);
    return out;
}

}  // namespace stream
