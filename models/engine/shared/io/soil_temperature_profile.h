// 面元与体元共用土壤初温剖面的序列化和检查，区分未配置与格式错误。

#pragma once

#include "projectjson.h"
#include "../physics/energyphysics.h"
#include <algorithm>
#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace soil_profile {

// Keep the FacetEB JSON-to-XML representation for both engines. Empty means
// unspecified; malformed input must survive the conversion to trigger a warning.
inline std::string pointText(const ProjectJson::Json& meteo) {
    const auto profile = meteo.find("soilTemperatureProfile");
    if (profile == meteo.end() || profile->is_null()) return {};
    if (!profile->is_array() || profile->empty()) return "invalid";
    std::ostringstream points;
    points.precision(9);
    for (const auto& point : *profile) {
        if (!point.is_object() || !point.contains("depth") || !point.at("depth").is_number() ||
            !point.contains("temperature") || !point.at("temperature").is_number()) return "invalid";
        points << point.at("depth").get<double>() << ' ' << point.at("temperature").get<double>() << ' ';
    }
    return points.str();
}

struct InitialProfile {
    std::vector<double> depthsM, valuesK;
    facetphysics::SoilProfile layersK{};
};

// Linear interpolation at finite-volume centres, constant outside the observations.
inline std::optional<InitialProfile> parse(const std::string& text) {
    InitialProfile result;
    auto& depths = result.depthsM;
    auto& values = result.valuesK;
    std::istringstream input(text);
    while (input >> std::ws && !input.eof()) {
        double depth, value;
        if (!(input >> depth >> value) || !std::isfinite(depth) || depth < 0 ||
            (!depths.empty() && depth <= depths.back()) || !std::isfinite(value) ||
            value < facetphysics::surfaceTemperatureMinK || value > facetphysics::surfaceTemperatureMaxK)
            return std::nullopt;
        depths.push_back(depth);
        values.push_back(value);
    }
    if (depths.empty()) return std::nullopt;
    for (size_t layer = 0; layer < facetphysics::soilLayers; ++layer) {
        const double centre = .5 * (facetphysics::soilEdges[layer] + facetphysics::soilEdges[layer + 1]);
        const size_t next = static_cast<size_t>(std::upper_bound(depths.begin(), depths.end(), centre) - depths.begin());
        result.layersK[layer] = next == 0 ? values.front() : next == depths.size() ? values.back()
            : values[next - 1] + (values[next] - values[next - 1]) * (centre - depths[next - 1]) / (depths[next] - depths[next - 1]);
    }
    return result;
}

} // namespace soil_profile
