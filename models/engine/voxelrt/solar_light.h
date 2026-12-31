#pragma once

#include "../shared/histream/structs_cg.h"
#include <algorithm>

namespace histream::voxelrt {

// Match referenceIrradianceRT and voxelRtThermalSolar. The transport kernels
// consume a normal beam, but the project and scene always store horizontal d.
inline constexpr float minSolarCosine = 0.01f;

inline LightSet transportLight(LightSet light)
{
    const float cosine = glm::normalize(light.direction).y;
    const float d = cosine >= minSolarCosine ? std::clamp(light.direct, 0.0f, 1.0f) : 0.0f;
    // Normalized illumination: beam * cos(zenith) + sky = 1. At grazing
    // angles put the unavailable direct share back into the diffuse sky.
    light.direct = d > 0.0f ? d / cosine : 0.0f;
    light.diffuse = 1.0f - d;
    return light;
}

} // namespace histream::voxelrt
