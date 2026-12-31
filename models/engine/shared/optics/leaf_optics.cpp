// 叶片光谱计算：PROSPECT-D 全谱与稀疏波段求值，以及 LIBERTY 针叶光谱适配。

#include "leaf_optics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace leafoptics {
namespace {

// 计算叶内吸收模型使用的一阶指数积分 E₁。
float expint(float x)
{
    // Exponential integral E1(x) = int_1^inf exp(-x t)/t dt (MATLAB expint),
    // used by PROSPECT. The former left-rectangle quadrature on t in [1,100)
    // cost ~1e5 exp() per call (2e8 per PROSPECT material, ~10 s of VoxelEB
    // start-up) and dropped the E1(100x) tail (5 % error at x = 0.01).
    // Standard evaluation: power series for x <= 1, Lentz continued fraction
    // for x > 1 (Numerical Recipes expint, n = 1), relative error ~1e-12.
    const double v = static_cast<double>(x);
    if (!(v > 0.0)) return std::numeric_limits<float>::infinity();
    constexpr double euler = 0.57721566490153286061;
    constexpr double eps = 1.0e-15;
    // 步骤 1：x <= 1 用幂级数 E1 = -γ - ln x - Σ (-x)^k/(k·k!)，γ 为欧拉常数。
    if (v <= 1.0) {
        double sum = 0.0;
        double term = 1.0;
        for (int k = 1; k < 200; ++k) {
            term *= -v / k;               // (-x)^k / k!
            const double delta = term / k;
            sum += delta;
            if (std::abs(delta) < eps * std::max(1.0, std::abs(sum))) break;
        }
        return static_cast<float>(-euler - std::log(v) - sum);
    }
    // 步骤 2：x > 1 用修正 Lentz 连分式求 E1 = exp(-x)·h；c 的初值取极大数以避免除零。
    double b = v + 1.0;
    double c = 1.0 / 1.0e-300;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < 200; ++i) {
        const double a = -static_cast<double>(i) * i;
        b += 2.0;
        d = 1.0 / (a * d + b);
        c = b + a / c;
        const double delta = c * d;
        h *= delta;
        if (std::abs(delta - 1.0) < eps) break;
    }
    return static_cast<float>(h * std::exp(-v));
}

} // namespace

// 按折射率和入射角范围计算界面平均透射率，供叶片与土壤模型共用。
float interfaceTransmittance(float alfa, float nr)
{
    const float pi = 3.1415926f;
    const float rd = pi / 180;
    const float n2 = nr * nr;
    const float np = n2 + 1;
    const float nm = n2 - 1;
    const float a = (nr + 1) * (nr + 1) / 2;
    const float k = -(n2 - 1) * (n2 - 1) / 4;
    const float sa = std::sin(alfa * rd);
    float b1 = 0;
    if (alfa != 90) b1 = std::sqrt((sa * sa - np / 2) * (sa * sa - np / 2) + k);
    const float b2 = sa * sa - np / 2;
    const float b = b1 - b2;
    const float b3 = b * b * b;
    const float a3 = a * a * a;
    const float ts = (k * k / (6 * b3) + k / b - b / 2) - (k * k / (6 * a3) + k / a - a / 2);
    const float tp1 = -2 * n2 * (b - a) / (np * np);
    const float tp2 = -2 * n2 * np * std::log(b / a) / (nm * nm);
    const float tp3 = n2 * (1 / b - 1 / a) / 2;
    const float tp4 = 16 * n2 * n2 * (n2 * n2 + 1) * std::log((2 * np * b - nm * nm) / (2 * np * a - nm * nm)) / (np * np * np * nm * nm);
    const float tp5 = 16 * n2 * n2 * n2 * (1 / (2 * np * b - nm * nm) - 1 / (2 * np * a - nm * nm)) / (np * np * np);
    const float tp = tp1 + tp2 + tp3 + tp4 + tp5;
    return (ts + tp) / (2 * sa * sa);
}

// 由叶片吸收组分和结构参数计算逐波长反射率与透射率。
Spectrum prospect(const ProspectCoefficients& coeff, const ProspectParameters& leaf)
{
    const float N = leaf.n;
    if (!std::isfinite(N) || N < 1.0f || !std::isfinite(leaf.cab) || leaf.cab < 0.0f ||
        !std::isfinite(leaf.cw) || leaf.cw < 0.0f || !std::isfinite(leaf.cdm) || leaf.cdm < 0.0f ||
        !std::isfinite(leaf.cs) || leaf.cs < 0.0f || !std::isfinite(leaf.car) || leaf.car < 0.0f ||
        !std::isfinite(leaf.anth) || leaf.anth < 0.0f) {
        throw std::runtime_error("Invalid PROSPECT parameters: N=" + std::to_string(N)
            + ", Cab=" + std::to_string(leaf.cab) + ", Cw=" + std::to_string(leaf.cw)
            + ", Cdm=" + std::to_string(leaf.cdm) + ", Cs=" + std::to_string(leaf.cs)
            + ", Car=" + std::to_string(leaf.car) + ", Anth=" + std::to_string(leaf.anth));
    }
    const size_t count = coeff.nr.size();
    if (count < static_cast<size_t>(prospectSampleCount) || coeff.kab.size() < count ||
        coeff.kw.size() < count || coeff.kdm.size() < count || coeff.ks.size() < count) {
        throw std::runtime_error("Incomplete PROSPECT coefficients");
    }
    const bool useCar = leaf.car > 0.0f && coeff.kca && coeff.kca->size() >= count;
    const bool useAnth = leaf.anth > 0.0f && coeff.kcant && coeff.kcant->size() >= count;

    Spectrum result{std::vector<float>(count), std::vector<float>(count)};
    for (size_t i = 0; i < count; ++i) {
        const float nr = coeff.nr[i];
        // 步骤 1：各成分吸收之和除以层数 N 得单层吸收 Kall，再得单层透过率 tau（含 E1 项）；
        //         Kall = 0 时无吸收，tau = 1。car / anth 为 0 时不参与运算，与原 5 参数版本逐位相同。
        float absorb = leaf.cab * coeff.kab[i] + leaf.cdm * coeff.kdm[i] + leaf.cw * coeff.kw[i] + leaf.cs * coeff.ks[i];
        if (useCar) absorb += leaf.car * (*coeff.kca)[i];
        if (useAnth) absorb += leaf.anth * (*coeff.kcant)[i];
        const float Kall = absorb / N;

        const float tau = Kall > 0 ? (1 - Kall) * std::exp(-Kall) + Kall * Kall * expint(Kall) : 1.0f;

        // 步骤 2：用 interfaceTransmittance 求界面透射/反射（59° 入射 talf，半球 t12，反向 t21 = t12 / nr²），
        //         得单层平板含表面项的 (Ra, Ta) 与内部多次反射后的 (r, tt)。
        const float talf = interfaceTransmittance(59, nr);
        const float ralf = 1 - talf;
        const float t12 = interfaceTransmittance(90, nr);
        const float r12 = 1 - t12;
        const float t21 = t12 / (nr * nr);
        const float r21 = 1 - t21;

        float denom = 1 - r21 * r21 * tau * tau;
        const float Ta = talf * tau * t21 / denom;
        const float Ra = ralf + r21 * tau * Ta;

        const float tt = t12 * tau * t21 / denom;
        const float r = r12 + r21 * tau * tt;

        if (N == 1.0f || tt == 0.0f) {
            result.reflectance[i] = Ra;
            result.transmittance[i] = Ta;
            continue;
        }

        // Stokes stacking of the N-1 inner layers, with the zero-absorption limit.
        float Rsub, Tsub;
        if (r + tt >= 1) {
            Tsub = tt / (tt + (1 - tt) * (N - 1));
            Rsub = 1 - Tsub;
        } else {
            const float D = std::sqrt((1 + r + tt) * (1 + r - tt) * (1 - r + tt) * (1 - r - tt));
            const float rq = r * r;
            const float tq = tt * tt;
            const float a = (1 + rq - tq + D) / (2 * r);
            const float b = (1 - rq + tq + D) / (2 * tt);
            const float bNm1 = std::pow(b, N - 1);
            const float bN2 = bNm1 * bNm1;
            const float a2 = a * a;
            denom = a2 * bN2 - 1;
            Rsub = a * (bN2 - 1) / denom;
            Tsub = bNm1 * (a2 - 1) / denom;
        }

        // 步骤 4：与第一层（含表面）合并，得到叶片总透射率与反射率。
        denom = 1 - Rsub * r;
        result.transmittance[i] = Ta * Tsub / denom;
        result.reflectance[i] = Ra + Ta * Rsub * tt / denom;
    }
    return result;
}

// 将 LIBERTY 的针叶结果转换到共用叶片光谱表示。
Spectrum needleSpectrum(const liberty::Parameters& leaf)
{
    static_assert(firstWavelength == liberty::firstWavelength);
    const auto samples = liberty::spectrum(leaf);
    constexpr int step = liberty::wavelengthStep;
    constexpr int count = (liberty::sampleCount - 1) * step + 1;
    Spectrum result{std::vector<float>(count), std::vector<float>(count)};
    for (int i = 0; i < count; ++i) {
        const auto& left = samples[i / step];
        const auto& right = samples[std::min(i / step + 1, liberty::sampleCount - 1)];
        const double fraction = static_cast<double>(i % step) / step;
        result.reflectance[i] = static_cast<float>(left.reflectance + fraction * (right.reflectance - left.reflectance));
        result.transmittance[i] = static_cast<float>(left.transmittance + fraction * (right.transmittance - left.transmittance));
    }
    return result;
}

// 仅为有波段权重的波长预计算界面系数，保存波段权重索引。
void ProspectBandEvaluator::build(const ProspectCoefficients& coeff,
                                  const std::vector<std::vector<std::pair<int, double>>>& bandWeights)
{
    wavelengths.clear();
    weights.clear();
    bandCount = static_cast<int>(bandWeights.size());
    const size_t count = coeff.nr.size();
    hasCar = coeff.kca && coeff.kca->size() >= count;
    hasAnth = coeff.kcant && coeff.kcant->size() >= count;
    if (count == 0 || bandCount == 0) return;

    std::vector<std::vector<BandWeight>> byWl(count);
    for (int b = 0; b < bandCount; ++b) {
        for (const auto& [idx, w] : bandWeights[static_cast<size_t>(b)]) {
            if (idx >= 0 && static_cast<size_t>(idx) < count && w != 0.0)
                byWl[static_cast<size_t>(idx)].push_back({b, w});
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (byWl[i].empty()) continue;
        const float nr = coeff.nr[i];
        const float talf = interfaceTransmittance(59, nr);
        const float t12 = interfaceTransmittance(90, nr);
        const float t21 = t12 / (nr * nr);
        WavelengthEntry entry{};
        entry.kab = coeff.kab[i];
        entry.kw = coeff.kw[i];
        entry.kdm = coeff.kdm[i];
        entry.ks = coeff.ks[i];
        entry.kca = hasCar ? (*coeff.kca)[i] : 0.0f;
        entry.kcant = hasAnth ? (*coeff.kcant)[i] : 0.0f;
        entry.talf = talf;
        entry.ralf = 1.0f - talf;
        entry.t12 = t12;
        entry.r12 = 1.0f - t12;
        entry.t21 = t21;
        entry.r21 = 1.0f - t21;
        entry.weightStart = static_cast<int>(weights.size());
        entry.weightCount = static_cast<int>(byWl[i].size());
        for (const auto& bw : byWl[i]) weights.push_back(bw);
        wavelengths.push_back(entry);
    }
}

// 按当前叶片参数计算有效波长，并把加权反射与透射写入各波段数组。
void ProspectBandEvaluator::evaluate(const ProspectParameters& leaf, double* bandReflectance, double* bandTransmittance) const
{
    for (int b = 0; b < bandCount; ++b) {
        bandReflectance[b] = 0.0;
        bandTransmittance[b] = 0.0;
    }
    const float N = std::max(1.0f, leaf.n);
    const float cab = std::max(0.0f, leaf.cab);
    const float cw = std::max(0.0f, leaf.cw);
    const float cdm = std::max(0.0f, leaf.cdm);
    const float cs = std::max(0.0f, leaf.cs);
    const float car = hasCar ? std::max(0.0f, leaf.car) : 0.0f;
    const float anth = hasAnth ? std::max(0.0f, leaf.anth) : 0.0f;
    for (const auto& e : wavelengths) {
        float absorb = cab * e.kab + cdm * e.kdm + cw * e.kw + cs * e.ks;
        if (car > 0.0f) absorb += car * e.kca;
        if (anth > 0.0f) absorb += anth * e.kcant;
        const float Kall = absorb / N;
        const float tau = Kall > 0.0f ? (1.0f - Kall) * std::exp(-Kall) + Kall * Kall * expint(Kall) : 1.0f;
        float denom = 1.0f - e.r21 * e.r21 * tau * tau;
        const float Ta = e.talf * tau * e.t21 / denom;
        const float Ra = e.ralf + e.r21 * tau * Ta;
        const float tt = e.t12 * tau * e.t21 / denom;
        const float r = e.r12 + e.r21 * tau * tt;
        float refl = Ra, tran = Ta;
        if (N != 1.0f && tt != 0.0f) {
            float Rsub, Tsub;
            if (r + tt >= 1.0f) {
                Tsub = tt / (tt + (1.0f - tt) * (N - 1.0f));
                Rsub = 1.0f - Tsub;
            } else {
                const float D = std::sqrt((1.0f + r + tt) * (1.0f + r - tt) * (1.0f - r + tt) * (1.0f - r - tt));
                const float rq = r * r;
                const float tq = tt * tt;
                const float a = (1.0f + rq - tq + D) / (2.0f * r);
                const float b = (1.0f - rq + tq + D) / (2.0f * tt);
                const float bNm1 = std::pow(b, N - 1.0f);
                const float bN2 = bNm1 * bNm1;
                const float a2 = a * a;
                denom = a2 * bN2 - 1.0f;
                Rsub = a * (bN2 - 1.0f) / denom;
                Tsub = bNm1 * (a2 - 1.0f) / denom;
            }
            denom = 1.0f - Rsub * r;
            tran = Ta * Tsub / denom;
            refl = Ra + Ta * Rsub * tt / denom;
        }
        const int end = e.weightStart + e.weightCount;
        for (int k = e.weightStart; k < end; ++k) {
            const auto& bw = weights[static_cast<size_t>(k)];
            bandReflectance[bw.band] += static_cast<double>(refl) * bw.weight;
            bandTransmittance[bw.band] += static_cast<double>(tran) * bw.weight;
        }
    }
    for (int b = 0; b < bandCount; ++b) {
        bandReflectance[b] = std::clamp(bandReflectance[b], 0.0, 1.0);
        bandTransmittance[b] = std::clamp(bandTransmittance[b], 0.0, 1.0);
    }
}

} // namespace leafoptics
