#include "../../shared/imaging/thermal_vulkan.h"
#include "../../shared/imaging/physics/brightness.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main()
{
    try {
        stream::ThermalVulkan gpu;
        constexpr std::size_t width = 35, stride = 37, rows = 2, offset = stride + 1;
        const std::vector<double> waves{3.0, 10.9, 20.0};
        std::vector<stream::ThermalVulkanSample> samples(width * rows);
        const std::size_t size = stride * (rows + 1);
        std::vector<std::vector<float>> brightness(waves.size(), std::vector<float>(size, -1.0f));
        auto surface = brightness;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            auto& sample = samples[i];
            sample.weights = {0.22f, 0.16f, 0.31f, 0.24f};
            sample.temperaturesK = {317.0f, 287.0f, 310.0f, 291.0f};
            sample.observation = {0.91f, 0.07f, i % 2 == 0 ? 260.0f : 0.0f, i % 5 == 0 ? 0.0f : 1.0f};
            // Low emissivity and a fixed LST normaliser expose stale Planck constants.
            if (i % 7 == 1) {
                sample.weights = {0.03f, 0.04f, 0.08f, 0.10f};
                sample.observation[0] = 0.45f;
                sample.observation[1] = 0.75f;
            }
        }
        gpu.render(samples, waves, offset, stride, width, brightness, surface);
        for (std::size_t band = 0; band < waves.size(); ++band) {
            for (std::size_t i = 0; i < size; ++i) {
                if (i < offset || (i - offset) / stride >= rows || (i - offset) % stride >= width) {
                    if (brightness[band][i] != -1.0f || surface[band][i] != -1.0f)
                        throw std::runtime_error("Vulkan thermal tile wrote outside its raster window");
                    continue;
                }
                const auto& sample = samples[(i - offset) / stride * width + (i - offset) % stride];
                if (sample.observation[3] == 0.0f) {
                    if (!std::isnan(brightness[band][i]) || !std::isnan(surface[band][i]))
                        throw std::runtime_error("Vulkan thermal tile failed to preserve missing data");
                    continue;
                }
                const auto wave = waves[band];
                double emitted = 0.0;
                for (std::size_t k = 0; k < sample.weights.size(); ++k)
                    emitted += sample.weights[k] * stream::planck(sample.temperaturesK[k], wave);
                const auto sky = sample.observation[2] > 0.0f ? stream::planck(sample.observation[2], wave) : 0.0;
                const auto expectedBrightness = stream::inversePlanck(emitted + sample.observation[1] * sky, wave);
                const auto expectedSurface = stream::inversePlanck(emitted / sample.observation[0], wave);
                if (!(std::abs(brightness[band][i] - expectedBrightness) < 0.0003 &&
                      std::abs(surface[band][i] - expectedSurface) < 0.0003))
                    throw std::runtime_error("Vulkan thermal tile differs from the double-precision Planck reference");
            }
        }
        std::cout << "STREAM thermal Vulkan checks passed on " << gpu.deviceName() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
