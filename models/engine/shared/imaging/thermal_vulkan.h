#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace stream {

struct alignas(16) ThermalVulkanSample {
    std::array<float, 4> weights{};
    std::array<float, 4> temperaturesK{};
    std::array<float, 4> observation{}; // normaliser, reflectivity, sky K, valid
};

class ThermalVulkan {
public:
    ThermalVulkan();
    ~ThermalVulkan();
    ThermalVulkan(const ThermalVulkan&) = delete;
    ThermalVulkan& operator=(const ThermalVulkan&) = delete;

    const std::string& deviceName() const;
    void render(const std::vector<ThermalVulkanSample>& samples, const std::vector<double>& wavelengths,
                std::size_t outputOffset, std::size_t rowStride, std::size_t width,
                std::vector<std::vector<float>>& brightness, std::vector<std::vector<float>>& surface);

private:
    class Implementation;
    std::unique_ptr<Implementation> m_impl;
};

} // namespace stream
