#ifndef HISTREAM_FACET_THERMAL_SHARED_H
#define HISTREAM_FACET_THERMAL_SHARED_H

#ifdef __cplusplus
#include <cmath>
namespace facetphysics {
#define FACET_INLINE inline
#define FACET_POWER std::pow
constexpr float kStefanBoltzmann = 5.670374419e-8f;
#else
#define FACET_INLINE
#define FACET_POWER pow
const float kStefanBoltzmann = 5.670374419e-8f;
#endif

// Radiative contribution per kelvin before the solver's fourth-power
// derivative factor. The callers apply their existing linearisation rule.
FACET_INLINE float facetRadiativeResponse(float faces, float emissivity, float temperatureK)
{
    return faces * emissivity * kStefanBoltzmann * FACET_POWER(temperatureK, 3.0f);
}

#ifdef __cplusplus
} // namespace facetphysics
#endif
#undef FACET_POWER
#undef FACET_INLINE

#endif
