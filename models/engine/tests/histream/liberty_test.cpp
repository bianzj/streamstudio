// Check single-needle optical spectra against tabulated reference values and the shared wavelength grid.
#include "leaf_optics.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

// Compare default LIBERTY reflectance and transmittance at seven wavelengths before testing resampling.
int main()
{
    const auto baseline = liberty::spectrum({});
    // Single-needle columns from the IEEE RSCL MATLAB reference using the defaults.
    struct Reference { int wavelength; double reflectance; double transmittance; };
    const Reference reference[] = {
        {400, 0.0234713334, 0.0158094758},
        {550, 0.0915232579, 0.0914505029},
        {680, 0.0562309695, 0.0522797656},
        {850, 0.4896587917, 0.4026915299},
        {1450, 0.0946145911, 0.0959456590},
        {1950, 0.0261465616, 0.0194569431},
        {2500, 0.0258809321, 0.0195766680}
    };
    for (const auto& expected : reference) {
        const auto& sample = baseline[(expected.wavelength - liberty::firstWavelength) / liberty::wavelengthStep];
        if (std::abs(sample.reflectance - expected.reflectance) > 2e-6 ||
            std::abs(sample.transmittance - expected.transmittance) > 2e-6) {
            std::cerr << "LIBERTY reference mismatch at " << expected.wavelength << " nm: "
                      << sample.reflectance << ", " << sample.transmittance << '\n';
            return 1;
        }
    }
    const auto resampled = leafoptics::needleSpectrum({});
    const int index = 552 - leafoptics::firstWavelength;
    const int source = (550 - liberty::firstWavelength) / liberty::wavelengthStep;
    if (resampled.reflectance.size() != 2101 ||
        std::abs(resampled.reflectance[index] -
            (0.6 * baseline[source].reflectance + 0.4 * baseline[source + 1].reflectance)) > 1e-7 ||
        std::abs(resampled.transmittance[index] -
            (0.6 * baseline[source].transmittance + 0.4 * baseline[source + 1].transmittance)) > 1e-7) {
        std::cerr << "LIBERTY 1 nm interpolation mismatch at 552 nm\n";
        return 6;
    }
    const std::vector<float> nr(leafoptics::prospectSampleCount, 1.5f);
    const std::vector<float> absorption(nr.size(), 0.02f);
    const leafoptics::ProspectCoefficients coeff{nr, absorption, absorption, absorption, absorption};
    const auto lossless = leafoptics::prospect(coeff, {0, 0, 0, 0, 1.5f});
    const auto absorbing = leafoptics::prospect(coeff, {30, 0, 0, 0, 1.5f});
    if (std::abs(lossless.reflectance[0] + lossless.transmittance[0] - 1.0f) > 1e-6 ||
        !(absorbing.transmittance[0] < lossless.transmittance[0])) {
        std::cerr << "PROSPECT conservative scattering or absorption check failed\n";
        return 7;
    }
    for (const auto& sample : baseline) {
        if (!(sample.reflectance >= 0 && sample.transmittance >= 0 &&
              sample.reflectance + sample.transmittance <= 1.0 + 1e-12)) return 2;
    }
    auto wetNeedle = liberty::Parameters{};
    wetNeedle.water = 200;
    const auto wet = liberty::spectrum(wetNeedle);
    const int band = (1450 - liberty::firstWavelength) / liberty::wavelengthStep;
    if (!(wet[band].transmittance < baseline[band].transmittance)) return 3;

    auto transparent = liberty::Parameters{};
    transparent.airSpace = 1e-20f;
    transparent.baselineAbsorption = transparent.albinoAbsorption = 0;
    transparent.chlorophyll = transparent.water = transparent.ligninCellulose = transparent.nitrogen = 0;
    const auto unabsorbed = liberty::spectrum(transparent);
    for (const auto& sample : unabsorbed) {
        if (!std::isfinite(sample.reflectance) || !std::isfinite(sample.transmittance)) return 4;
    }

    auto invalid = liberty::Parameters{};
    invalid.cellDiameter = 0;
    try {
        liberty::spectrum(invalid);
        return 5;
    } catch (const std::runtime_error&) {
        std::cout << "Shared PROSPECT and LIBERTY checks passed\n";
    }
}
