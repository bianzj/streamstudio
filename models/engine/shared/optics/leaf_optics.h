#pragma once

#include "liberty.h"

#include <vector>

namespace leafoptics {

inline constexpr int firstWavelength = 400;
inline constexpr int prospectSampleCount = 2001;

struct ProspectParameters {
    float cab, cw, cdm, cs, n;
};

struct ProspectCoefficients {
    const std::vector<float>& nr;
    const std::vector<float>& kab;
    const std::vector<float>& kw;
    const std::vector<float>& kdm;
    const std::vector<float>& ks;
};

// Reflectance and transmittance on a 1 nm grid starting at 400 nm.
struct Spectrum {
    std::vector<float> reflectance;
    std::vector<float> transmittance;
};

Spectrum prospect(const ProspectCoefficients& coeff, const ProspectParameters& leaf);
Spectrum needleSpectrum(const liberty::Parameters& leaf);

// Mean interface transmittance, also used by the BSM soil model.
float interfaceTransmittance(float angle, float refractiveIndex);

} // namespace leafoptics
