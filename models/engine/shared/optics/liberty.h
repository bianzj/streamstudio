// LIBERTY 针叶模型的参数、字段映射与光谱接口；尺寸和质量单位见参数成员。

#pragma once

#include <array>

namespace liberty {

struct Parameters {
    float cellDiameter{40.0f};      // μm
    float airSpace{0.045f};          // Intercellular scattering determinant
    float needleThickness{1.6f};     // Equivalent thickness in cell layers
    float baselineAbsorption{0.0006f};
    float albinoAbsorption{2.0f};
    float chlorophyll{200.0f};       // mg/m²
    float water{100.0f};              // g/m²
    float ligninCellulose{40.0f};     // g/m²
    float nitrogen{1.0f};             // g/m²
};

struct ParameterField {
    const char* name;
    float Parameters::* member;
};

inline constexpr ParameterField fields[] = {
    {"cellDiameter", &Parameters::cellDiameter},
    {"airSpace", &Parameters::airSpace},
    {"needleThickness", &Parameters::needleThickness},
    {"baselineAbsorption", &Parameters::baselineAbsorption},
    {"albinoAbsorption", &Parameters::albinoAbsorption},
    {"chlorophyll", &Parameters::chlorophyll},
    {"water", &Parameters::water},
    {"ligninCellulose", &Parameters::ligninCellulose},
    {"nitrogen", &Parameters::nitrogen}
};

// 按字段表从调用方提供的读取器取得参数，保留未覆盖字段的默认值。
template <typename Read>
Parameters readParameters(Read read)
{
    Parameters parameters;
    for (const auto& field : fields) {
        auto& value = parameters.*field.member;
        value = read(field.name, value);
    }
    return parameters;
}

inline constexpr int firstWavelength = 400;
inline constexpr int wavelengthStep = 5;
inline constexpr int sampleCount = 421;

struct OpticalSample {
    double reflectance;
    double transmittance;
};

// Single-needle hemispherical reflectance and transmittance at 400–2500 nm.
std::array<OpticalSample, sampleCount> spectrum(const Parameters& parameters);

} // namespace liberty
