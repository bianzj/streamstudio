// LIBERTY 针叶光学模型：由细胞吸收、界面反射和多层堆叠生成反射与透射光谱。

#include "liberty.h"
#include "liberty_coefficients.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace liberty {
namespace {

// Dawson, Curran & Plummer (1998), doi:10.1016/S0034-4257(98)00007-8.
// Wavelength grid, angular quadrature and fractional-layer correction are
// checked against the authors' IEEE RSCL reference (doi:10.21982/e0ms-rs71).
constexpr double radiansPerDegree = 0.017453292519943295;

struct Interface {
    double outerReflectance;
    double innerReflectance;
};

// 对入射角积分求细胞界面的平均反射率。
Interface meanInterfaceReflectance(double refractiveIndex)
{
    const double criticalAngle = std::asin(1.0 / refractiveIndex);
    Interface result{0.0, 1.0 - 1.0 / (refractiveIndex * refractiveIndex)};
    for (int degree = 1; degree <= 90; ++degree) {
        const double angle = degree * radiansPerDegree;
        const double refracted = std::asin(std::sin(angle) / refractiveIndex);
        const double parallel = std::tan(angle - refracted) / std::tan(angle + refracted);
        const double perpendicular = std::sin(angle - refracted) / std::sin(angle + refracted);
        const double weight = std::sin(angle) * std::cos(angle) * radiansPerDegree;
        const double contribution = (parallel * parallel + perpendicular * perpendicular) * weight;
        result.outerReflectance += contribution;
        if (angle <= criticalAngle) result.innerReflectance += contribution;
    }
    return result;
}

const auto interfaces = [] {
    std::array<Interface, sampleCount> values{};
    for (int index = 0; index < sampleCount; ++index)
        values[index] = meanInterfaceReflectance(1.4891 - 0.0005 * index);
    return values;
}();

// 由吸收与球内传播路径计算单个球形细胞的透射率。
double sphereTransmission(double opticalDepth)
{
    if (opticalDepth < 1e-3) {
        // Limit of the path-length average through an absorbing sphere.
        return 1.0 + opticalDepth * (-2.0 / 3.0 + opticalDepth * (0.25 - opticalDepth / 15.0));
    }
    return 2.0 * (-std::expm1(-opticalDepth) - opticalDepth * std::exp(-opticalDepth))
        / (opticalDepth * opticalDepth);
}

// 合并细胞层间的反射与透射，处理等效层数中的小数部分。
OpticalSample stack(OpticalSample upper, OpticalSample lower)
{
    const double gap = 1.0 - upper.reflectance * lower.reflectance;
    return {upper.reflectance + upper.transmittance * upper.transmittance * lower.reflectance / gap,
            upper.transmittance * lower.transmittance / gap};
}

// 组合当前波长的生化吸收与细胞光学项，求单个针叶样本。
OpticalSample needleSample(double opticalDepth, const Interface& boundary, const Parameters& parameters)
{
    const double meanTransmission = sphereTransmission(opticalDepth);
    const double cellTransmission = (1.0 - boundary.innerReflectance) * meanTransmission
        / (1.0 - boundary.innerReflectance * meanTransmission);
    const double airSpace = parameters.airSpace;
    const double upward = airSpace / ((1.0 - cellTransmission) + 2.0 * airSpace * cellTransmission);
    const double exterior = boundary.outerReflectance;
    const double surfaceReflection = 2.0 * upward * exterior;
    const double escaping = upward * (1.0 - surfaceReflection) * cellTransmission;
    const double reflection = surfaceReflection + escaping;

    // Stable smaller root of the semi-infinite reflectance equation.
    const double quadratic = exterior + (1.0 - upward) * (1.0 - exterior) * cellTransmission;
    const double linear = 1.0 + exterior * escaping;
    const double discriminant = linear * linear - 4.0 * quadratic * reflection;
    const double infinite = 2.0 * reflection / (linear + std::sqrt(std::max(0.0, discriminant)));
    const double transmission = std::sqrt(std::max(0.0,
        (quadratic * infinite - exterior * escaping) * (1.0 - infinite * reflection)));

    const OpticalSample cell{reflection, transmission};
    const int layers = static_cast<int>(parameters.needleThickness);
    const double fraction = parameters.needleThickness - layers;
    OpticalSample finalLayer = cell;
    if (fraction > 0.0) {
        const double r2 = reflection * reflection;
        const double scaled = 1.0 + transmission;
        const double interpolation = 1.0
            + (64.0 / 3.0) * fraction * (fraction - 0.5) * (fraction - 1.0) * 0.001;
        const double t = std::pow(transmission, 1.0 + fraction) *
            std::pow(scaled * scaled - r2, 1.0 - fraction) /
            ((std::pow(scaled, 2.0 * (1.0 - fraction)) - r2) * interpolation);
        const double b = 1.0 + r2 - transmission * transmission;
        const double loss = 1.0 - t * t;
        const double r = 2.0 * reflection * loss /
            (b + std::sqrt(std::max(0.0, b * b - 4.0 * r2 * loss)));
        finalLayer = {r, t};
    }

    OpticalSample upper{0.0, 1.0};
    for (int layer = 1; layer < layers; ++layer) upper = stack(upper, cell);
    auto result = stack(upper, finalLayer);
    if (!std::isfinite(result.reflectance) || !std::isfinite(result.transmittance))
        throw std::runtime_error("LIBERTY produced a non-finite needle spectrum");
    result.reflectance = std::clamp(result.reflectance, 0.0, 1.0);
    result.transmittance = std::clamp(result.transmittance, 0.0, 1.0 - result.reflectance);
    return result;
}

} // namespace

// 在 LIBERTY 的离散波长网格上逐点求反射率和透射率。
std::array<OpticalSample, sampleCount> spectrum(const Parameters& parameters)
{
    for (const auto& field : fields) {
        const float value = parameters.*field.member;
        if (!std::isfinite(value) || value < 0.0f)
            throw std::runtime_error(std::string("Invalid LIBERTY parameter: ") + field.name);
    }
    if (parameters.cellDiameter <= 0.0f ||
        parameters.airSpace <= 0.0f || parameters.airSpace > 0.5f ||
        parameters.needleThickness < 1.0f || parameters.needleThickness > 10.0f)
        throw std::runtime_error("Invalid LIBERTY cellDiameter, airSpace or needleThickness");

    std::array<OpticalSample, sampleCount> result{};
    for (int index = 0; index < sampleCount; ++index) {
        const auto& band = coefficients[index];
        const double absorption = parameters.baselineAbsorption
            + parameters.chlorophyll * band.chlorophyll + parameters.water * band.water
            + parameters.albinoAbsorption * band.albino + parameters.ligninCellulose * band.ligninCellulose
            + parameters.nitrogen * band.protein;
        result[index] = needleSample(parameters.cellDiameter * absorption, interfaces[index], parameters);
    }
    return result;
}

} // namespace liberty
