#pragma once

#include "projectjson.h"
#include "../physics/unified_exchange.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace stream::water_input {

// 材料表包含未绑定的预设。仅对显式无效值报警，不能因此中止整个工程。
inline float positiveCapacity(const ProjectJson::Json& params, const char* key, float fallback, const std::string& name)
{
    if (!params.contains(key)) return fallback;
    const float value = ProjectJson::number(params, key, 0.0f);
    if (value > 0.0f && std::isfinite(value)) return value;
    std::cerr << "Warning: Water material '" << name << "': " << key
              << " must be finite and positive; using " << fallback << '\n';
    return fallback;
}

struct MixedLayer {
    float heatCapacity = static_cast<float>(unified::kWaterCapacity); // J m-3 K-1
    float mixingDepth = 2.0f;                                      // m
};

inline MixedLayer mixedLayer(const ProjectJson::Json& params, const std::string& name)
{
    MixedLayer layer;
    layer.heatCapacity = positiveCapacity(params, "heatCapacity", layer.heatCapacity, name);
    layer.mixingDepth = (std::max)(0.01f, ProjectJson::number(params, "mixingDepth", layer.mixingDepth));
    const float capacity = layer.heatCapacity * layer.mixingDepth;
    if (capacity > 0.0f && std::isfinite(capacity)) return layer;
    std::cerr << "Warning: Water material '" << name
              << "': heatCapacity * mixingDepth out of range; using default mixed layer\n";
    return {};
}

} // namespace stream::water_input
