// 叶片光学接口：定义 PROSPECT-D 输入、针叶适配和可重复使用的稀疏波段求值器。

#pragma once

#include "liberty.h"

#include <vector>

namespace leafoptics {

inline constexpr int firstWavelength = 400;
inline constexpr int prospectSampleCount = 2001;

struct ProspectParameters {
    float cab, cw, cdm, cs, n;
    // PROSPECT-D 扩展色素（2026-12-14，与 streamjax.optics.prospect 一致；缺省 0 时与原 5 参数逐位相同）：
    // car = 类胡萝卜素 Cca（μg cm⁻²），anth = 花青素 Cant（μg cm⁻²）。
    float car = 0.0f;
    float anth = 0.0f;
};

struct ProspectCoefficients {
    const std::vector<float>& nr;
    const std::vector<float>& kab;
    const std::vector<float>& kw;
    const std::vector<float>& kdm;
    const std::vector<float>& ks;
    // 可选 PROSPECT-D 吸收系数（optipar_new.csv 的 Kca、Kant）；为空时忽略 car / anth。
    const std::vector<float>* kca = nullptr;
    const std::vector<float>* kcant = nullptr;
};

// Reflectance and transmittance on a 1 nm grid starting at 400 nm.
struct Spectrum {
    std::vector<float> reflectance;
    std::vector<float> transmittance;
};

Spectrum prospect(const ProspectCoefficients& coeff, const ProspectParameters& leaf);
Spectrum needleSpectrum(const liberty::Parameters& leaf);

// 2026-12-16：面向多参数生理生化反演的稀疏波段 PROSPECT-D 求值器。
// 预计算各有效波长点的 Fresnel 界面透射/反射系数，只计算光学波段权重覆盖到的波长，与 full prospect + bandAverage 逐位同式。
struct ProspectBandEvaluator {
    struct WavelengthEntry {
        float kab, kw, kdm, ks, kca, kcant;
        float talf, ralf, t12, r12, t21, r21;
        int weightStart, weightCount;
    };
    struct BandWeight {
        int band;
        double weight;
    };
    int bandCount = 0;
    bool hasCar = false;
    bool hasAnth = false;
    std::vector<WavelengthEntry> wavelengths;
    std::vector<BandWeight> weights;

    void build(const ProspectCoefficients& coeff, const std::vector<std::vector<std::pair<int, double>>>& bandWeights);
    void evaluate(const ProspectParameters& leaf, double* bandReflectance, double* bandTransmittance) const;
};

// Mean interface transmittance, also used by the BSM soil model.
float interfaceTransmittance(float angle, float refractiveIndex);

} // namespace leafoptics
