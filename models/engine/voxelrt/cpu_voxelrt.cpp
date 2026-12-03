#include "../shared/io/engine_environment.h"
#include "cpu_voxelrt.h"

#include "../shared/physics/atmosphere_lut.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/io/fileio.h"
#include "../shared/geometry/geometry.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/physics/cpu_voxel_ray.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace histream::voxelrt {
namespace {

constexpr float goldenAngle = 2.39996323f;
constexpr float twoPi = 6.28318530718f;
constexpr int angleCount = 64;
constexpr int angleSetCount = 5;
constexpr float minSolarCosine = 0.01f;

struct Surface {
    glm::vec3 point;
    glm::vec3 normal;
    const MeshLink* material;
    Thermal temperature;
};

struct WaveBand {
    float wavelength;
    bool thermal;
    float sky;
};

void require(bool condition, const char* diagnostic)
{
    if (!condition) throw std::invalid_argument(std::string("VoxelRT native CPU: ") + diagnostic);
}

float wavelengthUm(float wavelength)
{
    return wavelength > 50.0f ? wavelength / 1000.0f : wavelength;
}

bool isSoil(const Surface& surface)
{
    return surface.material->type == static_cast<int>(Type::SOIL);
}

glm::vec3 hitNormal(const Surface& surface, const OccupiedVoxelHit& hit)
{
    if (isSoil(surface) || hit.axis < 0) return surface.normal;
    glm::vec3 normal(0.0f);
    normal[hit.axis] = static_cast<float>(hit.normalSign);
    return normal;
}

IndexRay indexRay(glm::vec3 origin, glm::vec3 direction, double minTime = 0.0)
{
    return {{origin.x, origin.y, origin.z}, {direction.x, direction.y, direction.z}, minTime};
}

std::array<glm::vec3, angleCount> diffuseDirections()
{
    std::array<glm::vec3, angleCount> directions{};
    for (int index = 0; index < angleCount / 2; ++index) {
        const double y = (2.0 * index + 1.0) / angleCount;
        const double horizontal = std::sqrt(1.0 - y * y);
        const double azimuth = index * 2.39996322972865332;
        directions[2 * index] = glm::vec3(horizontal * std::cos(azimuth), y, horizontal * std::sin(azimuth));
        directions[2 * index + 1] = -directions[2 * index];
    }
    return directions;
}

std::vector<std::string> bandNames(const VoxelrtIO& scene)
{
    std::vector<std::string> names;
    for (const float wave : scene.waves) {
        std::ostringstream label;
        if (wavelengthUm(wave) <= 2.5f) label << "Reflectance [-] @ ";
        else if (scene.isTemperature) label << "Brightness temperature [K] @ ";
        else label << "Spectral radiance [W m-2 sr-1 um-1] @ ";
        label << wave << " nm";
        names.push_back(label.str());
    }
    return names;
}

} // namespace

void validateCpuInput(const FileIO& input, bool experimentalOpaqueObjects)
{
    const auto& project = *input.m_pVoxelrtXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    const auto& background = project.scenexml.background;
    require(sensor.projection == Projection::PARALLAL && !settings.isUAVtrave &&
        sensor.viewAngles.size() == 1 && !stream_engine::environment("STREAM_ENGINE_SENSOR_CAMERA"),
        "requires one configured parallel view without a UAV or external camera");
    require(settings.n_sample == 1, "requires control.samples=1");
    require(sensor.isImage && !sensor.isDisplay && !sensor.isAlbedo && !sensor.isProcess &&
        !sensor.isRadiationProcess && !sensor.isEnergyProcess, "supports GeoTIFF image output only");
    require(!background.isDEM && !background.isLad && background.type == Type::SOIL &&
        background.angularEffectStrength == 0, "requires flat Lambertian soil without LAD");
    require(!settings.heterogeneousVoxel && settings.periodicNeighborCount == 0 && !settings.skyboxEnabled &&
        !project.atmospherexml.enabled, "heterogeneous cells, periodic edges, skybox and atmospheric correction are unavailable");
    require(!settings.acceleratedRadiationSolver, "requires the traditional voxel radiation solver");
    const int flags = voxelflags::resolve(settings.voxelDirectionRotation,
        settings.voxelDirectionRotationBlock, settings.voxelEmptySkip, settings.voxelProxyGeometry);
    require((flags & voxelflags::kDirRot) == 0 && (flags & voxelflags::kHdda) != 0,
        "requires legacy direction rotation with sparse empty-space skipping enabled");
    require(project.scenexml.primEntities.empty() || experimentalOpaqueObjects,
        "OBJ cells are experimental; explicitly set configuration.control.voxelCpuExperimentalOpaqueObjects=true or use GPU");
    for (const auto& entity : project.scenexml.primEntities) {
        require(entity.voxelizeFromObj && entity.type == Type::BUILDING &&
            std::all_of(entity.types.begin(), entity.types.end(), [](Type type) { return type == Type::BUILDING; }),
            "supports solid OBJ buildings and flat soil only");
    }
    require(!sensor.waves.empty(), "requires sensor bands");
    for (const float value : sensor.waves) {
        const float wave = wavelengthUm(value);
        require(std::isfinite(wave) && wave > 0.0f && (wave <= 2.5f || wave >= 6.0f),
            "supports optical bands and thermal bands at or above 6 micrometres");
    }
}

void runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, int threads)
{
    const auto& voxels = scene->m_voxelio->voxellinks;
    const auto* grid = scene->m_voxelio->nanoHandle.grid<int32_t>();
    require(grid && !voxels.empty(), "input does not contain any occupied cells");
    const auto& meshes = scene->m_meshio->meshLinks;
    const auto& instances = scene->m_instanceio->instanceLinks;
    const auto& optics = scene->m_meshio->spectrals;
    const auto& temperatures = scene->m_meshio->thermals;
    const std::size_t bandCount = scene->waves.size();
    std::vector<WaveBand> bands;
    for (const float wave : scene->waves) {
        const bool thermal = wavelengthUm(wave) > 2.5f;
        bands.push_back({wave, thermal, thermal ? atmospherePlanckRadiance(wave, scene->light.skyTemperature) : scene->light.diffuse});
    }
    const auto spectrum = [&](const Surface& surface, std::size_t band) -> const Spectral& {
        return optics.at(static_cast<std::size_t>(surface.material->spectralId) * bandCount + band);
    };

    std::vector<Surface> surfaces;
    surfaces.reserve(voxels.size());
    for (const auto& voxel : voxels) {
        const auto& mesh = meshes.at(instances.at(voxel.instanceId).meshId);
        const bool soil = mesh.type == static_cast<int>(Type::SOIL);
        require(voxel.isValid && voxel.hexId < 0 && mesh.angularEffectStrength == 0 &&
            ((soil && voxel.faceId == 5) || (mesh.type == static_cast<int>(Type::BUILDING) && voxel.faceId == 0)),
            "nonopaque or unsupported surface cell");
        auto normal = glm::vec3(0, 1, 0);
        if (!soil && glm::length(voxel.normal) > 0.5f) normal = glm::normalize(voxel.normal);
        const float dominant = (std::max)({std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)});
        const auto point = glm::vec3(voxel.voxelId) + glm::vec3(0.5f) + normal * (0.5f / dominant);
        const auto temperature = temperatures.at(mesh.thermalId);
        require(std::isfinite(temperature.sunlitTemperature) && temperature.sunlitTemperature > 0.0f &&
            std::isfinite(temperature.shadedTemperature) && temperature.shadedTemperature > 0.0f,
            "surface temperature must be positive and finite");
        const Surface surface{point, normal, &mesh, temperature};
        for (std::size_t band = 0; band < bandCount; ++band) {
            const auto& material = spectrum(surface, band);
            require(material.transmittance == 0 && material.reflectance >= 0 && material.reflectance <= 1,
                "surface spectra must be opaque with reflectance between zero and one");
        }
        surfaces.push_back(surface);
    }

    require(surfaces.size() <= std::numeric_limits<std::size_t>::max() / bandCount, "spectral field is too large");
    const std::size_t fieldSize = surfaces.size() * bandCount;
    std::vector<float> sun(surfaces.size());
    const auto light = glm::normalize(scene->light.direction);
    const float horizontalDirect = light.y >= minSolarCosine ? scene->light.direct * light.y : 0.0f;
    const float reference = horizontalDirect + scene->light.diffuse;
    const bool objects = !input->m_pVoxelrtXml->scenexml.primEntities.empty();
    std::cout << "VOXELRT_CPU\t" << (objects ? "experimental opaque OBJ NanoVDB cells" : "flat Lambertian NanoVDB soil")
              << '\t' << threads << " threads" << std::endl;
    std::cout << "PROGRESS\t15\tVoxelRT CPU solar visibility" << std::endl;
    cpu::parallelRanges(surfaces.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
        for (auto cell = begin; cell < end; ++cell) {
            const auto& surface = surfaces[cell];
            if (light.y < minSolarCosine) continue;
            const auto blocked = traceOccupiedVoxel(*grid, indexRay(surface.point, light, 0.01), static_cast<int>(cell));
            if (!blocked) sun[cell] = 1.0f;
        }
    });

    const auto directions = diffuseDirections();
    std::vector<float> environment(fieldSize), previous(fieldSize), current(fieldSize);
    const auto emission = [&](std::size_t cell, std::size_t band, bool sunlit) {
        const auto& surface = surfaces[cell];
        const auto& temperature = surface.temperature;
        return (1.0f - spectrum(surface, band).reflectance) * atmospherePlanckRadiance(bands[band].wavelength,
            sunlit ? temperature.sunlitTemperature : temperature.shadedTemperature);
    };
    for (int order = 1; order <= scene->collisionOrders; ++order) {
        cpu::parallelRanges(surfaces.size(), 16, threads, [&](std::size_t begin, std::size_t end) {
            std::vector<float> sum(bandCount);
            for (auto cell = begin; cell < end; ++cell) {
                const auto& surface = surfaces[cell];
                const auto id = glm::vec3(voxels[cell].voxelId);
                const float hash = std::sin(glm::dot(id, glm::vec3(12.9898f, 78.233f, 37.719f))) * 43758.5453f;
                const float shift = (hash - std::floor(hash)) * twoPi;
                const auto offset = cell * bandCount;
                std::fill_n(current.begin() + offset, bandCount, 0.0f);
                for (int set = 0; set < angleSetCount; ++set) {
                    std::fill(sum.begin(), sum.end(), 0.0f);
                    const float azimuth = shift + set * goldenAngle;
                    const float cosine = std::cos(azimuth), sine = std::sin(azimuth);
                    float totalWeight = 0.0f;
                    for (const auto& base : directions) {
                        const glm::vec3 ray(cosine * base.x + sine * base.z, base.y, -sine * base.x + cosine * base.z);
                        const float weight = glm::dot(surface.normal, ray);
                        if (weight <= 0.0f) continue;
                        totalWeight += weight;
                        const auto hit = traceOccupiedVoxel(*grid, indexRay(surface.point, ray, 0.00001), static_cast<int>(cell));
                        if (!hit) {
                            if (order == 1 && ray.y >= 0.0f)
                                for (std::size_t band = 0; band < bandCount; ++band) sum[band] += weight * bands[band].sky;
                            continue;
                        }
                        const auto source = static_cast<std::size_t>(hit->index);
                        const auto& emitter = surfaces.at(source);
                        const float cosine = glm::dot(hitNormal(emitter, *hit), light);
                        const bool sunlit = cosine > 0.0f && sun[source] != 0.0f;
                        const float beam = sunlit ? cosine * scene->light.direct : 0.0f;
                        for (std::size_t band = 0; band < bandCount; ++band) {
                            const float reflectance = spectrum(emitter, band).reflectance;
                            const float outgoing = order == 1
                                ? (bands[band].thermal ? emission(source, band, sunlit) : beam * reflectance)
                                : previous[source * bandCount + band] * reflectance;
                            sum[band] += weight * outgoing;
                        }
                    }
                    if (totalWeight > 0.0f)
                        for (std::size_t band = 0; band < bandCount; ++band) current[offset + band] += sum[band] / (totalWeight * angleSetCount);
                }
                for (std::size_t band = 0; band < bandCount; ++band) environment[offset + band] += current[offset + band];
            }
        });
        previous.swap(current);
        std::cout << "PROGRESS\t" << (20 + 50 * order / scene->collisionOrders) << "\tVoxelRT CPU diffuse order " << order << std::endl;
    }

    // Reconstruct the Lambertian soil environment using the same horizontal
    // tent footprint and sunlit-class boundary as the Vulkan observation pass.
    cpu::parallelRanges(surfaces.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
        auto access = grid->getAccessor();
        for (auto cell = begin; cell < end; ++cell) {
            const auto offset = cell * bandCount;
            const auto& surface = surfaces[cell];
            if (!isSoil(surface)) {
                std::copy_n(environment.begin() + offset, bandCount, previous.begin() + offset);
                continue;
            }
            const auto coordinate = voxels[cell].voxelId;
            std::fill_n(previous.begin() + offset, bandCount, 0.0f);
            float weightSum = 0.0f;
            for (int dz = -2; dz <= 2; ++dz) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const int neighbor = access.getValue(nanovdb::Coord(coordinate.x + dx, coordinate.y, coordinate.z + dz));
                    if (neighbor < 0 || sun.at(neighbor) != sun[cell]) continue;
                    const auto& neighborSurface = surfaces.at(neighbor);
                    if (!isSoil(neighborSurface) || neighborSurface.material->spectralId != surface.material->spectralId) continue;
                    const float weight = static_cast<float>((3 - std::abs(dx)) * (3 - std::abs(dz)));
                    weightSum += weight;
                    for (std::size_t band = 0; band < bandCount; ++band)
                        previous[offset + band] += weight * environment[static_cast<std::size_t>(neighbor) * bandCount + band];
                }
            }
            if (weightSum > 0.0f) {
                for (std::size_t band = 0; band < bandCount; ++band) previous[offset + band] /= weightSum;
            } else {
                std::copy_n(environment.begin() + offset, bandCount, previous.begin() + offset);
            }
        }
    });
    environment.swap(previous);

    const auto sample = [&](double x, double y) {
        const glm::vec3 position = glm::vec3(scene->sensor.viewInverse * glm::vec4(0, 0, 0, 1)) +
            glm::vec3((scene->voxelSize_XZY.x + 1) / 2, 0, (scene->voxelSize_XZY.z + 1) / 2);
        const glm::vec4 target = scene->sensor.projInverse * glm::vec4(x, y, 1, 1);
        const auto direction = glm::normalize(glm::vec3(scene->sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
        return traceOccupiedVoxel(*grid, indexRay(position, direction, 0.001));
    };
    const int width = scene->imageSize.x, height = scene->imageSize.y;
    require(width > 0 && height > 0, "invalid image size");
    require(static_cast<std::size_t>(width) <= std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height),
        "image dimensions are too large");
    const auto pixels = static_cast<std::size_t>(width) * height;
    require(pixels <= std::numeric_limits<std::size_t>::max() / bandCount, "image is too large");
    std::vector<float> image(pixels * bandCount);
    cpu::parallelRanges(pixels, 64, threads, [&](std::size_t begin, std::size_t end) {
        std::vector<float> samples(bandCount);
        for (auto pixel = begin; pixel < end; ++pixel) {
            const auto u = pixel % width, v = pixel / width;
            std::fill(samples.begin(), samples.end(), 0.0f);
            int covered = 0;
            const auto observe = [&](double du, double dv) {
                const auto hit = sample(2.0 * (u + du) / width - 1.0, 2.0 * (v + dv) / height - 1.0);
                if (!hit) return;
                const auto cell = static_cast<std::size_t>(hit->index);
                const auto& surface = surfaces.at(cell);
                if (isSoil(surface) && (hit->axis != 1 || hit->normalSign != 1)) return;
                ++covered;
                const float cosine = glm::dot(hitNormal(surface, *hit), light);
                const bool sunlit = cosine > 0.0f && sun[cell] != 0.0f;
                const float solar = sunlit ? scene->light.direct * cosine : 0.0f;
                for (std::size_t band = 0; band < bandCount; ++band) {
                    const float reflectance = spectrum(surface, band).reflectance;
                    const float reflected = reflectance * environment[cell * bandCount + band];
                    samples[band] += reflected + (bands[band].thermal ? emission(cell, band, sunlit) : reflectance * solar);
                }
            };
            observe(0.5, 0.5);
            if (covered == 0) {
                for (int sy = 0; sy < 4; ++sy)
                    for (int sx = 0; sx < 4; ++sx)
                        observe((sx + 0.5) / 4.0, (sy + 0.5) / 4.0);
            }
            if (covered == 0) continue;
            for (std::size_t band = 0; band < bandCount; ++band) {
                float value = samples[band] / covered;
                if (bands[band].thermal && scene->isTemperature)
                    value = value > 1.0e-6f ? atmosphereInversePlanckTemperature(bands[band].wavelength, value) : 0.0f;
                else if (!bands[band].thermal)
                    value = reference > 1.0e-6f ? value / reference : 0.0f;
                image[band * pixels + pixel] = value;
            }
        }
    });

    const auto angle = scene->angles.front();
    Eigen::VectorXd cx, cy;
    geometry.orthcorrect(scene, angle.vza, angle.vaa, cx, cy);
    std::vector<float> output(image.size());
    cpu::parallelRanges(pixels, 128, threads, [&](std::size_t begin, std::size_t end) {
        for (auto pixel = begin; pixel < end; ++pixel) {
            const auto x = pixel % width, y = pixel / width;
            const auto i = static_cast<int>(x * cx[0] + y * cx[1] + x * y * cx[2] + cx[3]);
            const auto j = static_cast<int>(x * cy[0] + y * cy[1] + x * y * cy[2] + cy[3]);
            if (i < 0 || i >= width || j < 0 || j >= height) continue;
            for (std::size_t band = 0; band < bandCount; ++band)
                output[band * pixels + pixel] = image[band * pixels + static_cast<std::size_t>(j) * width + i];
        }
    });
    std::filesystem::create_directories(scene->projectDir);
    if (!input->writeTIFData(scene->projectDir, output.data(), width, height, static_cast<int>(bandCount), angle,
                            -1.0f, "_v", -1, false, bandNames(*scene))) {
        throw std::runtime_error("VoxelRT native CPU GeoTIFF output failed");
    }
    std::cout << "PROGRESS\t100\tVoxelRT CPU complete" << std::endl;
}

} // namespace histream::voxelrt
