// VoxelEB 原生 CPU 入口：校验输入，分派平坦土壤或冠层求解，协调局地流场、成像与节点诊断。

#include "../shared/io/engine_environment.h"
#include "cpu_voxeleb.h"

#include <nlohmann/json.hpp>

#include "../shared/physics/atmosphere_lut.h"
#include "../shared/physics/voxel_microwave.h"
#include "../shared/histream/compo.h"
#include "../shared/physics/energy_convergence.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/io/fileio.h"
#include "../shared/geometry/geometry.h"
#include "../shared/compute/observation_time.h"
#include "../shared/geometry/scene.h"
#include "../shared/physics/shortwave_split.h"
#include "cpu_fluid_lbm.h"
#include "cpu_soil_energy.h"
#include "voxeleb.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/physics/cpu_voxel_transport.h"
#include "../raytracing/cpu_ray_sampling.h"
#include <cstdint>
#include <atomic>
#include <charconv>
#include <memory>
#include "cpu_leaf_bio.h"
#include "cpu_canopy_balance.h"
#include "cpu_eb_checkpoint.h"
#include "cpu_water_node.h"
#include "voxel_water_field.h"  // 2026-12-15：逐体元土壤水柱（CPU、GPU 共用）
#include "cpu_raster_soil.h"    // 2026-12-15：三维栅格参数的土壤含水量（原生 CPU）
#include "voxel_sensitivity.h"  // 2026-12-16：control.voxelSensitivity（与 GPU 共用）
#include <chrono>
#include <map>
#include "fluid_raster.h"
#include "../shared/physics/voxel_optics_cpp.h"
#include "../shared/physics/cpu_voxel_ray.h"
#include "../shared/physics/physical_constants.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一：Sellers、Johansen

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace histream::voxeleb {
namespace {

constexpr float solarCutoff = 0.01f;
// 2026-12-08 参数统一：σ·1e8，由 5.6704 改为 CODATA 2018 的 5.670374419（与着色器 Stefen_Boltzmann 同值）。
constexpr float broadbandStefan = static_cast<float>(physconst::kStefanBoltzmann * 1.0e8);
constexpr std::size_t shortwaveBands = 2001;

// 拒绝不满足 CPU 路径约束的输入，并在异常中标明后端。
void require(bool condition, const char* message)
{
    if (!condition) throw std::invalid_argument(std::string("VoxelEB native CPU: ") + message);
}

// 波长大于 50 时按纳米输入转换为微米，否则按微米使用。
float wavelengthUm(float wavelength)
{
    return wavelength > 50.0f ? wavelength / 1000.0f : wavelength;
}

// 仅接受闭区间 [0, 1] 内的比例值，NaN 不通过。
bool unitInterval(float value)
{
    return value >= 0.0f && value <= 1.0f;
}

// 网格表的第 0 行约定为背景材质，缺失时抛出越界异常。
const MeshLink& backgroundMaterial(const VoxelebIO& scene)
{
    return scene.m_meshio->meshLinks.at(0);
}

// 检查气象半开区间、物理取值与年内日序，并保证输出分钟严格递增。
void validateWeather(const VoxelebIO& scene)
{
    require(scene.startTimeNode >= 0 && scene.startTimeNode < scene.endTimeNode &&
        static_cast<std::size_t>(scene.endTimeNode) <= scene.meteos.size(),
        "meteorology interval [start, end) must fit wholly in the loaded rows");
    const int year = scene.m_year;
    const int maxDay = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) ? 366 : 365;
    long lastMinute = -1;
    for (int node = scene.startTimeNode; node < scene.endTimeNode; ++node) {
        const auto& meteo = scene.meteos[node];
        require(std::isfinite(meteo.t) && meteo.t >= 1.0f && meteo.t < maxDay + 1.0f &&
            std::isfinite(meteo.Ta) && meteo.Ta > -100.0f && meteo.Ta < 100.0f &&
            std::isfinite(meteo.ea) && meteo.ea >= 0.0f && std::isfinite(meteo.p) && meteo.p > 0.0f &&
            std::isfinite(meteo.u) && meteo.u >= 0.0f && std::isfinite(meteo.z) && meteo.z > 0.0f &&
            std::isfinite(meteo.Rin) && meteo.Rin >= 0.0f && std::isfinite(meteo.Rli) && meteo.Rli >= 0.0f &&
            std::isfinite(meteo.dTime) && meteo.dTime > 0.0f, "invalid meteorological forcing in selected nodes");
        const auto timestamp = tiffObservationMinute(meteo.t);
        const long minute = static_cast<long>(timestamp.dayOfYear) * 1440 + timestamp.minuteOfDay;
        require(minute > lastMinute, "selected weather nodes must have increasing, distinct output minutes");
        lastMinute = minute;
    }
}

// 按传感器波段顺序生成带波长单位的影像标签。
std::vector<std::string> bandNames(const VoxelebIO& scene)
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

// Trace once per view, not per band or meteorological node. In a uniform
// scene a byte mask suffices. With local airflow, each tile stores one index
// per pixel (-1: missed), or -N followed by N hits for a mixed pixel.
constexpr std::size_t tileSize = 256;
struct SoilView {
    glm::vec3 outgoing;
    std::vector<unsigned char> mask;
    std::vector<std::vector<int>> tiles;
};

// 对指定视角逐像元采样，保存有效土壤体元命中，供不同波段复用。
SoilView imageSoilVoxels(std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, const Angle& angle,
                         int samples, bool uniform, int threads)
{
    const auto& grid = *scene->m_voxelio->nanoHandle.grid<int32_t>();
    const auto& links = scene->m_voxelio->voxellinks;
    const int width = scene->imageSize.x, height = scene->imageSize.y;
    const auto pixels = static_cast<std::size_t>(width) * height;
    const auto tileCount = (pixels + tileSize - 1) / tileSize;
    SoilView view;
    if (uniform) view.mask.resize(pixels);
    else view.tiles.resize(tileCount);
    // Geometry::updateAngle uploads GPU buffers; use only its host camera path.
    const auto sensor = geometry.createSensor(scene->voxelSize_XZY, scene->voxelOrigin_XZY, angle.vza, angle.vaa);
    view.outgoing = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 1, 0)));
    Eigen::VectorXd cx, cy;
    geometry.orthcorrect(scene, angle.vza, angle.vaa, cx, cy);
    const auto origin = glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 0, 1)) +
        glm::vec3((scene->voxelSize_XZY.x + 1) / 2, 0, (scene->voxelSize_XZY.z + 1) / 2);
    // 将像面位置反投影为射线，无有效体元命中时返回 −1。
    const auto covered = [&](double x, double y) {
        const glm::vec4 target = sensor.projInverse * glm::vec4(2.0 * x / width - 1.0, 2.0 * y / height - 1.0, 1, 1);
        const auto direction = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
        const auto hit = voxelrt::traceOccupiedVoxel(grid, {{origin.x, origin.y, origin.z}, {direction.x, direction.y, direction.z}, 0.001});
        return hit && hit->axis == 1 && hit->normalSign == 1 && static_cast<std::size_t>(hit->index) < links.size() &&
            links[hit->index].isValid ? hit->index : -1;
    };

    cpu::parallelRanges(tileCount, 1, threads, [&](std::size_t begin, std::size_t end) {
        std::vector<int> hits;
        for (auto tile = begin; tile < end; ++tile) {
            if (!uniform) view.tiles[tile].reserve(tileSize);
            const auto stop = (std::min)(pixels, (tile + 1) * tileSize);
            for (auto pixel = tile * tileSize; pixel < stop; ++pixel) {
                const auto x = pixel % width, y = pixel / width;
                const double sx = x * cx[0] + y * cx[1] + x * y * cx[2] + cx[3];
                const double sy = x * cy[0] + y * cy[1] + x * y * cy[2] + cy[3];
                // Match the host's truncation toward zero; reject nonfinite mappings before conversion.
                if (!(sx > -1 && sx < width && sy > -1 && sy < height)) {
                    if (!uniform) view.tiles[tile].push_back(-1);
                    continue;
                }
                const int i = static_cast<int>(sx), j = static_cast<int>(sy);
                const auto source = static_cast<std::uint32_t>(j) * width + i;
                detail::sampleSoilPixel(source, samples, uniform,
                    [&](float u, float v) { return covered(double(i) + u, double(j) + v); }, hits);
                if (uniform) {
                    view.mask[pixel] = !hits.empty();
                    continue;
                }
                auto& indices = view.tiles[tile];
                if (hits.empty()) indices.push_back(-1);
                else if (std::all_of(hits.begin() + 1, hits.end(), [&](int h) { return h == hits.front(); }))
                    indices.push_back(hits.front());
                else {
                    indices.push_back(-static_cast<int>(hits.size()));
                    indices.insert(indices.end(), hits.begin(), hits.end());
                }
            }
        }
    });
    return view;
}

// 2026-12-15：voxelReflectance / voxelSolar（可空）：逐体元的等效反射率与太阳中红外项（三维栅格参数的逐列土壤光谱），
//   只用于逐体元视图（tiles）；为空时用单一的 reflectance / solarTerm（原路径，逐位不变）。
void renderSoilBand(const SoilView& view, float* output, float wave, float reflectance, float solarTerm, const Meteo& meteo,
                    bool sunlit, bool temperature, float environmentTemperature, const AtmosphereCorrection& correction,
                    const std::vector<SoilNodeResult>& results, std::vector<float>& radiances,
                    std::vector<float>& values, int threads,
                    const std::vector<float>* voxelReflectance = nullptr, const std::vector<float>* voxelSolar = nullptr)
{
    const bool thermal = wavelengthUm(wave) > 2.5f;
    const float reflected = thermal && meteo.Rli > 0.0f ? reflectance * atmospherePlanckRadiance(wave, environmentTemperature) : 0.0f;
    // 按波段求土壤信号：短波取反射分量，热波段叠加自发射和反射项。
    const auto signal = [&](const SoilState& state) {
        if (!thermal) return meteo.Rin > 1.0e-3f ? reflectance : 0.0f;
        const float kelvin = sunlit ? state.sunlitK : state.shadedK;
        return (1.0f - reflectance) * atmospherePlanckRadiance(wave, kelvin) + reflected + solarTerm;
    };
    // 对合成信号施加大气订正，再按请求转换为亮温。
    const auto finish = [&](float value) {
        value = atmosphereApplyCorrection(value, correction, wave, false);
        return thermal && temperature ? atmosphereInversePlanckTemperature(wave, value) : value;
    };
    if (voxelReflectance && voxelSolar && view.mask.empty()) {
        const float environment = thermal && meteo.Rli > 0.0f ? atmospherePlanckRadiance(wave, environmentTemperature) : 0.0f;
        cpu::parallelRanges(results.size(), 256, threads, [&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                const float rho = i < voxelReflectance->size() ? (*voxelReflectance)[i] : reflectance;
                const float solar = i < voxelSolar->size() ? (*voxelSolar)[i] : solarTerm;
                if (!thermal) radiances[i] = meteo.Rin > 1.0e-3f ? rho : 0.0f;
                else {
                    const float kelvin = sunlit ? results[i].state.sunlitK : results[i].state.shadedK;
                    radiances[i] = (1.0f - rho) * atmospherePlanckRadiance(wave, kelvin) + rho * environment + solar;
                }
                values[i] = finish(radiances[i]);
            }
        });
        cpu::parallelRanges(view.tiles.size(), 4, threads, [&](std::size_t begin, std::size_t end) {
            for (auto tile = begin; tile < end; ++tile) {
                const auto& indices = view.tiles[tile];
                auto pixel = tile * tileSize;
                for (std::size_t pos = 0; pos < indices.size();) {
                    const int index = indices[pos++];
                    if (index >= 0) output[pixel++] = values[index];
                    else if (index == -1) output[pixel++] = 0.0f;
                    else {
                        const int count = -index;
                        double sum = 0.0;
                        for (int k = 0; k < count; ++k) sum += radiances[indices[pos + k]];
                        output[pixel++] = finish(static_cast<float>(sum / count));
                        pos += count;
                    }
                }
            }
        });
        return;
    }
    if (!view.mask.empty()) {
        const float value = finish(signal(results.front().state));
        cpu::parallelRanges(view.mask.size(), 4096, threads, [&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) output[i] = view.mask[i] ? value : 0.0f;
        });
        return;
    }

    // Cache both single-cell output and raw radiance. A mixed pixel requires
    // averaging radiances, never averaging inverse-Planck temperatures.
    if (thermal) {
        cpu::parallelRanges(results.size(), 256, threads, [&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                radiances[i] = signal(results[i].state);
                values[i] = finish(radiances[i]);
            }
        });
    }
    const float optical = thermal ? 0.0f : finish(signal(results.front().state));
    cpu::parallelRanges(view.tiles.size(), 4, threads, [&](std::size_t begin, std::size_t end) {
        for (auto tile = begin; tile < end; ++tile) {
            const auto& indices = view.tiles[tile];
            auto pixel = tile * tileSize;
            for (std::size_t pos = 0; pos < indices.size();) {
                const int index = indices[pos++];
                if (index >= 0) output[pixel++] = thermal ? values[index] : optical;
                else if (index == -1) output[pixel++] = 0.0f;
                else {
                    const int count = -index;
                    double sum = 0.0;
                    if (thermal)
                        for (int k = 0; k < count; ++k) sum += radiances[indices[pos + k]];
                    output[pixel++] = thermal ? finish(static_cast<float>(sum / count)) : optical;
                    pos += count;
                }
            }
        }
    });
}

// 将表温与热收支各分量打包为节点诊断 JSON。
nlohmann::json describeFluxes(const SoilFluxes& flux, float temperatureK)
{
    return {{"temperatureK", temperatureK}, {"netRadiation", flux.netRadiation}, {"sensible", flux.sensible},
        {"latent", flux.latent}, {"storage", flux.storage}, {"residual", flux.residual}};
}

struct SoilResidualSummary {
    float maxSunlit{};
    float maxShaded{};
    std::size_t failed{};
    std::size_t retained{};
};

// 写出指定节点的 CPU 散射诊断，无法保存时报错。
void writeNativeScattering(const std::filesystem::path& directory, int node, int orders, std::size_t cells, bool canopy = true)
{
    // Do not leave a previous Vulkan attempt's ray counters attributed to OpenMP.
    const auto path = directory / ("scattering_node=" + std::to_string(node) + ".json");
    std::ofstream file(path, std::ios::trunc);
    const nlohmann::json data{{"schemaVersion", 1}, {"kind", "voxel-shortwave-scattering"},
        {"backend", "native-cpu"}, {"node", node}, {"activeVoxels", cells},
        {"solver", canopy ? "canopy-directional" : "uniform-ground"}, {"completedOrders", orders},
        {"rayCountersAvailable", false}};
    file << data.dump(2) << '\n';
    file.close();
    if (!file) throw std::runtime_error("Cannot save native scattering diagnostics");
}

// 保存当前节点的气象与能量结果，并在日志中报告收敛状态和文件位置。
void writeNodeDiagnostic(const std::filesystem::path& directory, int node, const Meteo& weather,
                         int soilMethod, bool sunlit, const SoilNodeResult& result,
                         std::size_t surface, std::size_t surfaceCount, int fluidSubsteps,
                         const SoilResidualSummary& summary, double maximum,
                         stream_engine::EnergyConvergence convergence)
{
    using namespace stream_engine;
    const auto path = directory / ("energy_balance_node=" + std::to_string(node) + ".json");
    std::ofstream diagnostic(path);
    nlohmann::json data{{"schemaVersion", 1}, {"kind", "voxel-energy-balance-diagnostics"},
        {"backend", "cpu"}, {"node", node}, {"julianTime", weather.t}, {"soilMethod", soilMethod},
        {"temperatureIterations", result.iterations}, {"budgetResidualToleranceWm2", 2.0},
        {"budgetResidualWithinTolerance", summary.failed == 0},
        {"failedUnits", summary.failed}, {"totalUnits", surfaceCount},
        {"unconvergedFraction", unconvergedFraction(summary.failed, surfaceCount)},
        {"convergenceStatus", energyConvergenceStatus(convergence)}, {"maxUnconvergedFraction", maximum},
        {"exceedsMaxUnconvergedFraction", unconvergedFraction(summary.failed, surfaceCount) > maximum},
        {"stateCommitted", convergence != EnergyConvergence::Aborted}, {"retainedPreviousStateUnits", summary.retained},
        {"unit", "W m-2"}, {"actualState", sunlit ? "sunlit" : "shaded"},
        {"sunlit", describeFluxes(result.sunlit, result.state.sunlitK)}, {"shaded", describeFluxes(result.shaded, result.state.shadedK)},
        {"soilProfileC", soilMethod == 2 ? nlohmann::json(result.state.profileC) : nlohmann::json(nullptr)}};
    if (fluidSubsteps > 0) {
        data["fluidSubsteps"] = fluidSubsteps;
        data["soilVoxelCount"] = surfaceCount;
        data["diagnosticSoilVoxelIndex"] = surface;
        data["diagnosticSoilVoxelSelection"] = summary.failed ? "first nonconverged" : "largest absolute residual across both states";
        data["maxAbsoluteSunlitResidualWm2"] = summary.maxSunlit;
        data["maxAbsoluteShadedResidualWm2"] = summary.maxShaded;
        data["failedSoilVoxelCount"] = summary.failed;
    }
    diagnostic << data.dump(2) << '\n';
    if (!diagnostic) throw std::runtime_error("VoxelEB native CPU could not write node diagnostics");
    std::cout << "ENERGY_BALANCE\tnode=" << node << "\titerations=" << result.iterations
              << "\tfailedUnits=" << summary.failed << "\ttotalUnits=" << surfaceCount
              << "\tconvergenceStatus=" << energyConvergenceStatus(convergence)
              << "\tdiagnostics=" << path.string() << std::endl;
}

class FlatSoilAirflow {
public:
    // 将平坦土壤表面映射到流场格网，预检各气象节点的子步要求。
    FlatSoilAirflow(const VoxelebIO& scene, const FluidXml& config, int threads)
        : m_config(config), m_direction(glm::radians(config.windDirection)),
          m_soilCell(scene.m_voxelio->voxellinks.size(), noCell)
    {
        require(std::isfinite(config.outputHeight) && std::isfinite(m_direction),
            "requires finite fluid output height and wind direction");
        const float spacing = (std::max)(0.1f, config.voxelSize);
        m_parameters.spacing = {spacing, spacing, spacing};
        // 由物理范围和流体格距向上取整，拒绝无法表示的格点数量。
        const auto cells = [&](float extent) {
            const double count = std::ceil(extent / spacing);
            require(std::isfinite(count) && count > 0.0 && count <= std::numeric_limits<int>::max(),
                "invalid fluid grid extent");
            return static_cast<int>(count);
        };
        m_dimensions = {cells(scene.sceneSize_XYZ.x),
            cells((std::max)(scene.sceneSize_XYZ.z, config.outputHeight + 0.5f * spacing)),
            cells(scene.sceneSize_XYZ.y)};
        std::size_t count = 1;
        constexpr std::size_t populationCellLimit = std::numeric_limits<std::uint32_t>::max() / 19U;
        for (int extent : m_dimensions) {
            require(count <= populationCellLimit / static_cast<std::size_t>(extent), "D3Q19 fluid grid exceeds 32-bit population addressing");
            count *= static_cast<std::size_t>(extent);
        }
        std::vector<FluidCellBoundary> boundaries(count);
        const auto& links = scene.m_voxelio->voxellinks;
        require(links.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "D3Q19 soil voxel count exceeds the surface index range");
        const float radiativeSpacing = (std::max)(0.01f, scene.stepsize_surface);
        // 将一个辐射格的覆盖区间转换为流体格起止下标。
        const auto gridRange = [&](int source, int extent) {
            const float lower = source * radiativeSpacing;
            const float upper = (source + 1.0f) * radiativeSpacing;
            if (upper <= 0.0f || lower >= extent * spacing) return std::pair<int, int>{1, 0};
            const double first = (std::max)(0.0f, std::floor(lower / spacing + 1.0e-5f));
            const double last = (std::min)(static_cast<double>(extent - 1), static_cast<double>(std::ceil(upper / spacing - 1.0e-5f)) - 1.0);
            return std::pair<int, int>{static_cast<int>(first), static_cast<int>(last)};
        };
        for (std::size_t index = 0; index < links.size(); ++index) {
            if (!links[index].isValid) continue;
            const auto cell = links[index].voxelId;
            require(cell.y < 0, "D3Q19 CPU currently requires a flat below-grid soil surface");
            const auto [xBegin, xEnd] = gridRange(cell.x, m_dimensions[0]);
            const auto [zBegin, zEnd] = gridRange(cell.z, m_dimensions[2]);
            for (int z = zBegin; z <= zEnd; ++z)
                for (int x = xBegin; x <= xEnd; ++x) {
                    auto& boundary = boundaries[static_cast<std::size_t>(z) * m_dimensions[0] + x];
                    if (boundary.surfaceIndex < 0) boundary.surfaceIndex = static_cast<int>(index);
                }
            const float x = std::floor(((std::max)(cell.x, 0) + 0.5f) * radiativeSpacing / spacing);
            const float z = std::floor(((std::max)(cell.z, 0) + 0.5f) * radiativeSpacing / spacing);
            if (x < m_dimensions[0] && z < m_dimensions[2])
                m_soilCell[index] = static_cast<std::size_t>(z) * m_dimensions[0] + static_cast<std::size_t>(x);
        }
        const auto& first = scene.meteos[scene.startTimeNode];
        float maximumWind = first.u;
        for (const auto& weather : scene.meteos) maximumWind = (std::max)(maximumWind, weather.u);
        m_parameters.maxPhysicalSpeed = config.maxVelocity;
        m_parameters.latticeVelocityScale = (std::max)({1.0f, maximumWind / 0.08f, config.maxVelocity / 0.18f});
        m_parameters.ambientWind = wind(first.u);
        m_parameters.timestep = config.timeStep;
        m_parameters.buoyancy = config.buoyancy;
        m_parameters.vegetationDrag = config.dragCoefficient;
        m_parameters.thermalCoupling = config.thermalCoupling;
        m_parameters.diffusivity = config.diffusivity;
        m_parameters.smokeEmission = config.smokeEmission;
        m_background.resize(m_dimensions[1], background(first));
        m_lattice = std::make_unique<CpuFluidLattice>(m_dimensions, std::move(boundaries), m_parameters, m_background, threads);
        for (int node = scene.startTimeNode; node < scene.endTimeNode; ++node) substeps(scene.meteos[node]);
    }

    // 用当前气象和上一节点表温推进流体格网，返回实际子步数。
    int advance(const Meteo& weather, const std::vector<SoilNodeResult>& prior, int threads)
    {
        m_surfaces.resize(prior.size());
        cpu::parallelRanges(prior.size(), 512, threads, [&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) m_surfaces[i] = {prior[i].state.sunlitK, prior[i].state.shadedK};
        });
        const int steps = substeps(weather);
        std::fill(m_background.begin(), m_background.end(), background(weather));
        m_parameters.ambientWind = wind(weather.u);
        m_parameters.timestep = (std::max)(0.1f, weather.dTime) / steps;
        for (int step = 0; step < steps; ++step) m_lattice->step(m_parameters, m_background, m_surfaces, threads);
        return steps;
    }

    // 在地表对应位置采样局地气象，并返回供土壤求解使用的气动阻力。
    float soilForcing(std::size_t surface, SoilWeather& weather) const
    {
        const auto index = m_soilCell[surface];
        float speed = weather.windMps;
        if (index != noCell) {
            const auto& cell = m_lattice->cells()[index];
            weather.airTemperatureC = cell.scalar.temperatureK - 273.15f;
            const auto [u, w, v] = cell.velocity;
            speed = std::sqrt(u * u + w * w + v * v);
        }
        if (!m_config.localExchange) return 0.0f;
        const float height = (std::max)(0.5f * m_parameters.spacing[1], 0.02f);
        const float logHeight = std::log(height / 0.01f);
        return (std::max)(1.0f, logHeight * logHeight / (0.4f * 0.4f * (std::max)(speed, 0.05f)));
    }

    // 从当前格点状态提取速度和开尔文气温，交给共用栅格写出器。
    void write(const VoxelebIO& scene, const Meteo& weather) const
    {
        writeFluidRasters(scene.projectDir, m_dimensions, m_parameters.spacing, scene.sceneOrigin_XYZ.x,
            scene.sceneOrigin_XYZ.y + scene.sceneSize_XYZ.y, m_config.outputHeight, tiffObservationMinute(weather.t),
            m_config.outputWind, m_config.outputAirTemperature, [&](std::size_t index) {
                const auto& cell = m_lattice->cells()[index];
                return FluidRasterCell{false, cell.velocity, cell.scalar.temperatureK};
            });
    }

private:
    // 将气象气温转为 K，保留水汽压并以零烟浓度初始化。
    static FluidScalars background(const Meteo& weather) { return {weather.Ta + 273.15f, 0.0f, weather.ea}; }
    // 按配置风向把标量风速分解到水平 x、z 轴，垂直分量为零。
    FluidVector wind(float speed) const { return {speed * std::sin(m_direction), 0.0f, speed * std::cos(m_direction)}; }

    // 分别估算标量输运与流动需要的子步数，采用两者较大值。
    int substeps(const Meteo& weather) const
    {
        const double scalarSteps = std::ceil((std::max)(0.1f, weather.dTime) / (std::max)(0.001f, m_config.timeStep));
        require(scalarSteps >= 1.0 && scalarSteps <= std::numeric_limits<int>::max(), "D3Q19 fluid timestep requests too many substeps");
        const int horizontalCells = (std::max)(m_dimensions[0], m_dimensions[2]);
        const float latticeWind = weather.u / m_parameters.latticeVelocityScale;
        const int flowSteps = weather.u > 0.001f
            ? static_cast<int>((std::min)(4096.0, std::ceil(horizontalCells / (std::max)(0.01, static_cast<double>(latticeWind)))))
            : 1;
        return (std::max)(static_cast<int>(scalarSteps), flowSteps);
    }

    static constexpr auto noCell = std::numeric_limits<std::size_t>::max();
    FluidXml m_config;
    float m_direction;
    FluidIndex m_dimensions{};
    FluidParametersCpu m_parameters;
    std::vector<std::size_t> m_soilCell;
    std::vector<FluidScalars> m_background;
    std::vector<std::array<float, 2>> m_surfaces;
    std::unique_ptr<CpuFluidLattice> m_lattice;
};

} // namespace

// 校验并整理 CPU 场景的几何、气象与材质输入，定位起始节点栅格。
void prepareCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry)
{
    const auto& project = *input->m_pVoxelebXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    const auto& background = project.scenexml.background;
    const auto& terrain = background.terrainEnvironment;
    const bool canopy = !project.scenexml.primEntities.empty();
    require(!project.fluidxml.enabled || !project.fluidxml.enhanced, "enhanced fluid wind requires Vulkan");
    // 2026-12-15：LAD 栅格（isLad / ladfile 及三维栅格参数）写成逐体元 leafDensity，原生 CPU 同样支持，不再拒绝。
    require(background.type == Type::SOIL && !background.isDEM &&
        unitInterval(background.angularEffectStrength), "requires flat soil without terrain");
    if (canopy) {
        require(!project.fluidxml.enabled, "canopy fluid coupling requires Vulkan");
        for (const auto& e : project.scenexml.primEntities)
            require(e.type == Type::VEGETATION && std::all_of(e.types.begin(), e.types.end(), [](Type t) {return t == Type::VEGETATION;}),
                "canopy energy requires vegetation on soil; buildings and water require Vulkan");
    }
    require(!terrain.airEnabled && !terrain.soilEnabled && terrain.co2ValleyExcess == 0.0f &&
        !settings.urbanCanyon,
        // 2026-12-08 公式统一（规范 §1.23）：MOST 缺省开，CPU 回退也支持（平坦土壤即场景，见 cpu_soil_energy.cpp）。
        "requires meteorology without urban or terrain exchange");
    require(project.fluidxml.enabled || (!project.fluidxml.localExchange && !project.fluidxml.outputWind &&
        !project.fluidxml.outputAirTemperature), "requires fluid.enabled for local exchange or fluid output");
    require(!settings.heterogeneousVoxel && settings.periodicNeighborCount == 0 && !settings.skyboxEnabled &&
        !settings.acceleratedRadiationSolver,
        "requires traditional radiation without heterogeneous cells, periodic edges or skybox");
    require(sensor.projection == Projection::PARALLAL && !sensor.viewAngles.empty() && !settings.isUAVtrave &&
        settings.n_sample > 0 && settings.n_sample <= std::numeric_limits<int>::max() - 16 &&
        !stream_engine::environment("STREAM_ENGINE_SENSOR_CAMERA") && !stream_engine::environment("STREAM_ENGINE_OBSERVER_MANIFEST"),
        "requires configured parallel views and positive sample count without UAV, external camera or observer capture");
    for (const auto& view : sensor.viewAngles)
        require(std::isfinite(view[0]) && std::isfinite(view[1]), "requires finite view angles");
    if (project.atmospherexml.enabled)
        require(std::isfinite(sensor.position.z) && !project.atmospherexml.lutFile.empty() &&
            std::filesystem::is_regular_file(project.atmospherexml.lutFile), "requires a sensor height and an atmosphere LUT");
    require(sensor.isImage && !sensor.isDisplay && !sensor.isAlbedo &&
        (canopy || (!sensor.isProcess && !sensor.isRadiationProcess && !sensor.isEnergyProcess)),
        "requires image output; process products currently require the canopy solver");
    // 2026-12-08 参数统一：Tsold 有效范围由 220–373 K 改为统一的 175–380 K（与 GPU、牛顿限幅一致）。
    require(project.meteoxml.meta.Tsold >= 175.0f && project.meteoxml.meta.Tsold <= 380.0f,
        "meteo.Tsold must be between 175 and 380 K");
    require(!sensor.waves.empty(), "requires sensor bands");
    for (const float wavelength : sensor.waves) {
        const float wave = wavelengthUm(wavelength);
        require(std::isfinite(wave) && wave >= 0.4f, "requires wavelengths at or above 400 nm");
    }

    input->readDefined(scene->m_defined);
    Compo().createCompProperty(input, scene);
    if (canopy) Voxeleb().uploadSetting(input, scene);
    if (!Scene().createPrimObjScene(input, scene) || !geometry.createGeometry(input, scene))
        throw std::runtime_error("VoxelEB native CPU could not prepare scene geometry");
    require(scene->imageSize.x > 0 && scene->imageSize.y > 0 && scene->m_voxelio->nanoHandle.grid<int32_t>() &&
        !scene->m_voxelio->voxellinks.empty(), "invalid image dimensions or empty soil grid");
    if (canopy) {
        Voxeleb host;
        host.updateSetting(scene);
        host.uploadAero(input, scene);
        require(!scene->aeroconds.empty() && std::none_of(scene->aeroconds.begin(), scene->aeroconds.end(),
            [](const auto& aero) { return aero.type == 1; }), "missing or urban aerodynamic parameters require Vulkan");
        require(scene->shortwaveScatteringOrders >= 1 && scene->shortwaveScatteringOrders <= 3, "invalid scattering orders");
        for (const auto& v : scene->m_voxelio->voxellinks) {
            const auto mesh = scene->m_instanceio->instanceLinks.at(v.instanceId).meshId;
            const auto& m = scene->m_meshio->meshLinks.at(mesh);
            require(v.hexId < 0 && (mesh == 0 || (m.type == int(Type::VEGETATION) && scene->m_meshio->canopies.at(m.canopyId).structureType < 2)),
                    "heterogeneous cells or participating media require Vulkan");
        }
    }
    const auto& link = backgroundMaterial(*scene);
    const auto& soil = scene->m_meshio->soilsets.at(link.bioId);
    static_assert(kCpuSoilHistoryNodes == TLASTNUM && kCpuSoilMemoryModes == SOIL_MEMORY_MODES);
    require(soil.method >= 0 && soil.method <= 2 && soil.brdfModel == 0 && std::isfinite(soil.rss) && soil.rss >= 0.0f &&
        unitInterval(soil.smc) && unitInterval(soil.SatWater) && std::isfinite(soil.cs) && soil.cs > 0.0f &&
        std::isfinite(soil.rhos) && soil.rhos > 0.0f && std::isfinite(soil.lambdas) && soil.lambdas >= 0.0f &&
        std::isfinite(soil.Tsoil) && soil.Tsoil > -100.0f && soil.Tsoil < 100.0f,
        "requires valid opaque soil properties and thermal storage method 0, 1 or 2");
    const auto spectral = static_cast<std::size_t>(link.spectralId);
    const auto& optics = scene->m_meshio->spectrals;
    const auto& fixed = scene->m_meshio->fixedSpectrals;
    for (std::size_t band = 0; band < scene->waves.size(); ++band) {
        const auto& item = optics.at(spectral * scene->waves.size() + band);
        require(unitInterval(item.reflectance) && item.transmittance == 0.0f, "requires opaque soil at all requested bands");
    }
    for (std::size_t band = 0; band <= shortwaveBands; ++band) {
        const auto& item = fixed.at(spectral * (shortwaveBands + 1) + band);
        require(unitInterval(item.reflectance) && item.transmittance == 0.0f, "requires opaque soil in the energy spectrum");
    }
    scene->projectDir = project.projectDir;
    scene->isTemperature = sensor.isTemperature;
    // CPU 直接 readMeteo，不经过 GPU 的 uploadMeteo；两条 CPU 路径都从场景读初值。
    scene->initialSoilProfileC = project.meteoxml.initialSoilProfileC;
    input->readMeteo(scene->m_defined, scene->n_node, scene->meteos, scene->atomconds);
    scene->startTimeNode = project.meteoxml.startTimeNode;
    scene->endTimeNode = project.meteoxml.endTimeNode;
    validateWeather(*scene);
    // 2026-12-15：三维栅格参数（与 GPU voxeleb.cpp upload 同一函数）：植被 LAI / 冠层高度写逐体元 leafDensity。
    scene->surfaceRasters = surface_raster::prepare(project.scenexml.surfaceRastersJson, background, *scene,
                                                    surface_raster::nodeTime(*scene, scene->startTimeNode), "VoxelEB");
}

namespace {
#include "cpu_canopy_radiation.h"
#include "cpu_canopy_image.h"
#include "cpu_canopy_run.h"
} // namespace

// 根据场景转入冠层或平坦土壤路径，逐节点求解并返回运行状态码。
int runCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, int threads,
                    std::vector<histream::mw3d::VoxelTempState>* finalTemps, std::vector<float>* finalSoilMoisture)
{
    using namespace stream_engine;
    if (finalTemps) finalTemps->clear();
    if (finalSoilMoisture) finalSoilMoisture->clear();
    const auto& project = *input->m_pVoxelebXml;
    const auto& link = backgroundMaterial(*scene);
    const auto& soil = scene->m_meshio->soilsets.at(link.bioId);
    const auto& fixed = scene->m_meshio->fixedSpectrals;
    const auto& optics = scene->m_meshio->spectrals;
    // 2026-12-15：土壤光谱行（逐列土壤光谱时为代表柱的 BSM 变体行；无流场时各柱同一强迫、同一状态，代表柱即全部柱）。
    std::size_t soilRow = static_cast<std::size_t>(link.spectralId);
    std::size_t spectralBase = soilRow * (shortwaveBands + 1);
    // 2026-12-08 参数统一：已校验 [0,1]，由 Sellers/Johansen 各自处理分母和孔隙度下界。
    const float saturated = soil.SatWater;
    auto material = soilAtMoisture(*input, *scene, soil.smc, saturated);
    const auto& profile = scene->initialSoilProfileC;
    if (profile) std::cerr << "VoxelEB CPU: meteo.soilTemperatureProfile "
        << (soil.method == 2 ? "selected for depth initialization" : "ignored (not depth)") << '\n';
    // 2026-12-15：工程键 configuration.scene.soilWater 优先，环境变量 STREAM_ENGINE_VOXEL_WATER 兼容；流场不再拒绝。
    auto water = CpuWaterInput::read(false, project.scenexml.soilWaterJson);
    // 2026-12-15：三维栅格参数的土壤含水量（不开 soilWater 时逐体元材质与逐列光谱；开 soilWater 时只作水柱表层初值）。
    RasterSoilNode rasterSoil;
    rasterSoil.reserve(*input, *scene, water.enabled, saturated);
    std::vector<float> rasterInitial;
    if (const auto rasters = scene->surfaceRasters) {
        const double start = surface_raster::nodeTime(*scene, scene->startTimeNode);
        if (rasters->soil()) {
            // 水柱初值与诊断用水柱饱和度，不能先按背景材质截断；负值仍表示无覆盖。
            rasterInitial = rasters->soilMoisture(start, scene->m_voxelio->voxellinks, scene->m_instanceio->instanceLinks,
                                                  scene->m_meshio->meshLinks, water.enabled ? nullptr : &scene->m_meshio->soilsets);
            if (water.enabled)
                for (auto& theta : rasterInitial) theta = (std::min)(theta, float(water.config.saturation));
        }
        if (!rasterSoil.active())  // 只有植被栅格，或以 soilWater 为准：开局写一次诊断
            rasters->writeProducts(scene->projectDir, start, rasters->soil() ? &rasterInitial : nullptr, material.moistureFraction,
                                   scene->m_voxelio->voxellinks, scene->m_instanceio->instanceLinks, scene->m_meshio->meshLinks,
                                   water.enabled ? "native-cpu+soilWater" : "native-cpu");
    }
    const std::vector<float>* waterInitial = water.enabled && !rasterInitial.empty() ? &rasterInitial : nullptr;
    if (!project.scenexml.primEntities.empty())
        return runCanopy(input, scene, geometry, threads, material, water, finalTemps, finalSoilMoisture, &rasterSoil, waterInitial);
    // 2026-12-16：control.voxelSensitivity 只在冠层路径（有对象）与 GPU 实现；平坦土壤路径只写 warning 与跳过记录。
    if (!project.settingxml.voxelSensitivityGroups.empty()) {
        std::vector<sensitivity::Record> records;
        for (const auto& group : project.settingxml.voxelSensitivityGroups) {
            sensitivity::Record record;
            record.name = group.name;
            record.parameter = sensitivity::parameterName(group.parameter);
            record.step = group.step;
            record.status = "skipped";
            record.message = "native CPU flat-soil path (no scene objects) does not support voxelSensitivity; use the Vulkan backend";
            records.push_back(record);
        }
        auto warnings = project.settingxml.voxelSensitivityWarnings;
        warnings.push_back("原生 CPU 平坦土壤路径（场景没有对象）不支持 control.voxelSensitivity，已跳过（GPU 后端支持）");
        std::cerr << "VOXEL_SENSITIVITY\twarning\t" << warnings.back() << std::endl;
        sensitivity::writeIndex(scene->projectDir, "native-cpu", scene->endTimeNode - 1, 0.0f,
                                project.settingxml.voxelSensitivityIterations, 0.0, records, warnings);
    }
    float directAbsorption{}, diffuseAbsorption{};
    // 在光谱变化后重新按直射和漫射谱形累加短波吸收系数。
    const auto refreshAbsorption = [&]() {
        directAbsorption = diffuseAbsorption = 0.0f;
        for (std::size_t band = 0; band < shortwaveBands; ++band) {
            const auto& shape = input->m_unitShortwaveShapes.at(band);
            const float absorptance = 1.0f - fixed.at(spectralBase + band).reflectance;
            directAbsorption += shape.direct * 0.001f * absorptance;
            diffuseAbsorption += shape.diffuse * 0.001f * absorptance;
        }
    };
    refreshAbsorption();
    // 2026-12-15：三维栅格参数的逐列土壤含水量（或作 soilWater 初值）使各列不同：逐体元求解、逐体元光谱行（成像与宽带吸收）。
    //   未配置时 rasterPerVoxel = false，以下全部走原路径（逐位不变）。
    const bool rasterPerVoxel = rasterSoil.active() || waterInitial != nullptr;
    const bool uniformViews = !project.fluidxml.enabled && !rasterPerVoxel;

    const auto names = bandNames(*scene);
    const auto bandCount = scene->waves.size();
    const auto pixels = static_cast<std::size_t>(scene->imageSize.x) * scene->imageSize.y;
    require(pixels <= std::vector<float>().max_size() / bandCount, "image bandwidth exceeds host address space");
    std::vector<float> image(pixels * bandCount);
    // Avoid keeping an unbounded stack of view masks (especially the variable
    // per-sample airflow tiles). Oversized views are retraced one at a time.
    require(pixels <= std::numeric_limits<std::uint32_t>::max(), "image exceeds pixel sampler index range");
    std::vector<SoilView> views;
    std::size_t remaining = 128u * 1024u * 1024u;
    // 用当前采样配置构建给定视角的土壤命中表。
    const auto traceView = [&](const Angle& angle) {
        return imageSoilVoxels(scene, geometry, angle, project.settingxml.n_sample, uniformViews, threads);
    };
    if (scene->endTimeNode - scene->startTimeNode > 1) for (const auto& angle : scene->angles) {
        if (pixels > remaining / (uniformViews ? 1 : sizeof(int))) break;
        auto view = traceView(angle);
        std::size_t bytes = view.mask.capacity() + view.tiles.capacity() * sizeof(std::vector<int>);
        for (const auto& tile : view.tiles) bytes += tile.capacity() * sizeof(int);
        if (bytes > remaining) break;
        remaining -= bytes;
        views.push_back(std::move(view));
    }
    std::unique_ptr<FlatSoilAirflow> airflow;
    if (project.fluidxml.enabled) airflow = std::make_unique<FlatSoilAirflow>(*scene, project.fluidxml, threads);
    const bool perVoxel = airflow || rasterPerVoxel;  // 2026-12-15
    const auto& links = scene->m_voxelio->voxellinks;
    const auto activeCount = static_cast<std::size_t>(std::count_if(links.begin(), links.end(),
        [](const VoxelLink& voxel) { return voxel.isValid; }));
    // Flat soil without airflow shares one solution across its active surface voxels.
    const auto solveCount = perVoxel ? links.size() : std::size_t{1};
    // 逐体元模式检查链接有效位，均质模式只需存在有效地表。
    const auto active = [&](std::size_t surface) { return perVoxel ? links[surface].isValid != 0 : activeCount > 0; };
    require(activeCount > 0, "soil grid contains no active surfaces");
    // Each update reads only its own prior state; airflow has already copied
    // the temperatures. Keep just one copy of the column and history per cell.
    SoilNodeResult initial{};
    initial.state = initialSoilState(project.meteoxml.meta.Tsold, soil.Tsoil,
                                     soil.method == 2 && profile ? &*profile : nullptr);
    std::vector<SoilNodeResult> results(solveCount, initial);
    std::vector<float> radiances(solveCount), values(solveCount);
    const auto diagnosticDir = std::filesystem::path(scene->projectDir) / "diagnostics";
    std::filesystem::create_directories(diagnosticDir);

    std::cout << "VOXELEB_CPU\tflat soil\tmethod=" << soil.method << '\t' << threads << " threads";
    if (soil.method == 1) std::cout << "\tsoilInertiaHistory=" << (material.fullHistory ? "full" : "truncated");
    std::cout << "\tviews=" << scene->angles.size() << "\tcachedViews=" << views.size() << "\tsamples=" << project.settingxml.n_sample;
    if (airflow) std::cout << "\tfluid=D3Q19\tlocalExchange=" << project.fluidxml.localExchange;
    std::cout << std::endl;
    const double maximum = project.settingxml.maxUnconvergedFraction;
    int exitCode = 0;
    bool lastSunlit = false, ranNode = false;  // 2026-12-15：供 finalTemps
    // 2026-12-15：逐体元水柱。无流场时全部土壤体元共用一个解（同一强迫），各柱结果相同；有流场时逐体元求解，各柱独立。
    std::unique_ptr<VoxelWaterField> field;
    if (water.enabled) {
        try {
            field = std::make_unique<VoxelWaterField>(water, *input, *scene, "native-cpu", waterInitial);  // 2026-12-15：栅格初值
        } catch (const std::exception& e) {
            std::cerr << "VOXEL_WATER\tfallback\tfixed moisture: " << e.what() << std::endl;
            water.enabled = false;
        }
    }
    std::vector<SoilMaterial> materials;
    std::vector<float> voxelMoisture;
    std::vector<float> voxelReflectance, voxelSolar;  // 2026-12-15：逐体元光谱行的本波段等效反射率与太阳中红外项
    // 2026-12-15：逐列土壤光谱变体表（与冠层路径、GPU 同一函数）；平坦土壤路径的成像与宽带吸收取代表柱的变体行。
    water_optics::SoilSpectrumVariants variants;
    if (field && water.options.soilSpectrum == SoilSpectrumMethod::perColumn) {
        variants.reserve(*input, *scene, water.config.saturation, water.options.soilSpectrumStep);
        if (airflow && variants.active())
            std::cerr << "VOXEL_WATER\tsoilSpectrum\tnative CPU flat soil with fluid: images and broadband absorption use the "
                         "representative column's spectrum (per-voxel energy balance still uses per-column moisture)" << std::endl;
    }
    std::size_t representative = 0;  // 无流场时代表全部土壤体元的那个体元（第一个有效体元）
    while (representative < links.size() && !links[representative].isValid) ++representative;
    CpuEbCheckpoint checkpoint(*input, *scene, results, exitCode, water, field.get());
    physical_flow::forEnergyNodes(checkpoint.firstNode(), scene->endTimeNode, [&](int node) {
        const auto& meteo = scene->meteos.at(node);
        scene->k_node = node;
        scene->meteo = meteo;
        auto& angle = scene->angles.front();
        Geometry::updateSolarAngle(scene, angle);
        const auto& measured = input->m_meteoMeasuredSplit.at(node);
        const auto split = shortwave_split::split(project.lightxml.diffuseFractionMode, project.lightxml.direct,
            meteo.Rin, angle.sza, static_cast<int>(std::floor(meteo.t)), measured[0], measured[1]);
        scene->nodeDirectFraction = split.directFraction;
        // 与 Vulkan 一致，先用上一节点表温推进空气，再准备本节点水热和光谱参数。
        const int fluidSteps = airflow ? airflow->advance(meteo, results, threads) : 0;
        bool optical = false;
        if (field) {
            // 2026-12-15：土壤光谱按 soilSpectrum（per-column：代表柱的变体行；field-mean：改写背景行，原行为）。
            optical = field->updateOptics(*input, *scene, field->begin(node, meteo.dTime), &variants);
            const int row = field->voxelSpectralRow(representative);
            soilRow = row >= 0 ? static_cast<std::size_t>(row) : static_cast<std::size_t>(link.spectralId);
            spectralBase = soilRow * (shortwaveBands + 1);
            if (optical || field->perColumnSpectra()) refreshAbsorption();
            field->materials(*input, *scene, material, materials);
            voxelMoisture = field->voxelSurfaceMoisture();
        } else if (rasterSoil.update(*input, *scene, node, material, materials, voxelMoisture)) {
            optical = true;  // 2026-12-15：三维栅格参数（逐体元材质与光谱行，见 cpu_raster_soil.h）
        }
        const bool perVoxelMaterial = field || rasterSoil.active();
        // 按当前计算粒度取本体元或代表体元的材质，无局地参数时共用默认材质。
        const auto& nodeMaterial = [&](std::size_t surface) -> const SoilMaterial& {
            return perVoxelMaterial ? materials.at(perVoxel ? surface : representative) : material;
        };
        // 2026-12-15：逐体元光谱行（rasterPerVoxel 时）：宽带吸收按行缓存（每节点重算，行内容可能刚被解析）。
        const auto& spectralRows = scene->voxelSpectralRows;
        // 优先使用已解析的逐体元光谱行，否则回退到原网格行。
        const auto voxelRow = [&](std::size_t surface) {
            return surface < spectralRows.size() && spectralRows[surface] >= 0 ? static_cast<std::size_t>(spectralRows[surface])
                                                                               : static_cast<std::size_t>(link.spectralId);
        };
        std::map<std::size_t, std::pair<float, float>> rowAbsorption;
        if (rasterPerVoxel) {
            for (std::size_t i = 0; i < links.size(); ++i) {
                const auto row = voxelRow(i);
                if (rowAbsorption.count(row)) continue;
                float direct = 0.0f, diffuse = 0.0f;
                for (std::size_t band = 0; band < shortwaveBands; ++band) {
                    const auto& shape = input->m_unitShortwaveShapes.at(band);
                    const float absorptance = 1.0f - fixed.at(row * (shortwaveBands + 1) + band).reflectance;
                    direct += shape.direct * 0.001f * absorptance;
                    diffuse += shape.diffuse * 0.001f * absorptance;
                }
                rowAbsorption[row] = {direct, diffuse};
            }
        }
        const bool sunlit = std::cos(static_cast<double>(angle.sza) * 0.017453292519943295) > solarCutoff;
        const float beam = meteo.Rin * split.directFraction * directAbsorption;
        const float sky = meteo.Rin * (1.0f - split.directFraction) * diffuseAbsorption;
        const SoilWeather weather{meteo.Ta, meteo.ea, meteo.p, meteo.u, meteo.z,
            sunlit ? beam : 0.0f, sky + (sunlit ? 0.0f : beam), meteo.Rli, meteo.dTime, sunlit,
            project.settingxml.stabilityCorrection, project.settingxml.heatRoughnessKb};
        if (!perVoxel) {
            results.front() = solveSoilNode(weather, nodeMaterial(0), results.front().state);
        } else {
            cpu::parallelRanges(solveCount, 32, threads, [&](std::size_t begin, std::size_t end) {
                for (auto surface = begin; surface < end; ++surface) {
                    if (!active(surface)) continue;
                    auto localWeather = weather;
                    if (rasterPerVoxel) {  // 2026-12-15：本体元光谱行的宽带吸收
                        const auto& a = rowAbsorption.at(voxelRow(surface));
                        const float localBeam = meteo.Rin * split.directFraction * a.first;
                        const float localSky = meteo.Rin * (1.0f - split.directFraction) * a.second;
                        localWeather.absorbedDirectShortwave = sunlit ? localBeam : 0.0f;
                        localWeather.absorbedDiffuseShortwave = localSky + (sunlit ? 0.0f : localBeam);
                    }
                    const float localResistance = airflow ? airflow->soilForcing(surface, localWeather) : 0.0f;
                    results[surface] = airflow
                        ? solveSoilNode(localWeather, nodeMaterial(surface), results[surface].state, localResistance)
                        : solveSoilNode(localWeather, nodeMaterial(surface), results[surface].state);
                }
            });
        }
        // 回扣水柱后再观测；微波仍读取求解时保存的 voxelMoisture。
        if (field) {
            field->finish(node, *input, *scene, meteo.dTime, [&](std::size_t idx) {
                const auto& r = perVoxel ? results[idx] : results.front();
                return VoxelWaterSample{r.state.sunlitK, r.state.shadedK, sunlit ? 1.0f : 0.0f,
                                        r.sunlit.latent, r.shaded.latent, 0.0f, 0.0f, r.retainedPreviousState};
            }, optical);
        }
        SoilResidualSummary residuals;
        std::size_t firstFailed = 0, largestResidual = solveCount;
        // 非有限残差视为无穷大，避免最大残差统计漏掉无效解。
        const auto absoluteResidual = [](float residual) {
            return std::isfinite(residual) ? std::abs(residual) : std::numeric_limits<float>::infinity();
        };
        for (std::size_t i = 0; i < solveCount; ++i) {
            if (!active(i)) continue;
            const float sunlitResidual = absoluteResidual(results[i].sunlit.residual);
            const float shadedResidual = absoluteResidual(results[i].shaded.residual);
            if (largestResidual == solveCount ||
                (std::max)(sunlitResidual, shadedResidual) > (std::max)(residuals.maxSunlit, residuals.maxShaded)) largestResidual = i;
            residuals.maxSunlit = (std::max)(residuals.maxSunlit, sunlitResidual);
            residuals.maxShaded = (std::max)(residuals.maxShaded, shadedResidual);
            const auto represented = perVoxel ? std::size_t{1} : activeCount;
            if (!results[i].converged) {
                if (!residuals.failed) firstFailed = i;
                residuals.failed += represented;
            }
            if (results[i].retainedPreviousState) residuals.retained += represented;
        }
        // 2026-12-01 健壮优先：未收敛比例超过 maximum 不再中止，降为 Warning（结果可疑，已标注），
        // 本节点照常提交状态、写出 GeoTIFF，运行继续到下一个节点。
        const auto convergence = classifyEnergyConvergenceRobust(residuals.failed, activeCount, maximum).status;
        auto sample = largestResidual == solveCount ? 0 : largestResidual;
        if (residuals.failed) sample = firstFailed;
        if (convergence == EnergyConvergence::Warning) exitCode = kEnergyConvergenceWarningExit;

        const float environmentTemperature = std::pow(meteo.Rli / broadbandStefan, 0.25f) * 100.0f;
        const auto imageSpectralBase = soilRow * bandCount;  // 2026-12-15：逐列土壤光谱时为代表柱变体行
        const auto& atmosphere = project.atmospherexml;
        const float altitudeKm = (std::max)(0.0f, project.sensorxml.position.z) / 1000.0f;
        const auto solar = glm::normalize(geometry.createLight(angle.sza, angle.saa, split.directFraction,
            1.0f - split.directFraction, 0.0f, 0.0f).direction);
        const float projection = (std::max)(solar.y, 0.0f) / (std::max)(solar.y, 0.05f);
        const glm::vec3 up{0.0f, 1.0f, 0.0f};
        for (std::size_t view = 0; view < scene->angles.size(); ++view) {
            auto& observation = scene->angles[view];
            SoilView scratch;
            if (view >= views.size()) scratch = traceView(observation);
            const auto& camera = view < views.size() ? views[view] : scratch;
            observation.sza = angle.sza;
            observation.saa = angle.saa;
            for (std::size_t band = 0; band < bandCount; ++band) {
                const float wave = scene->waves[band];
                const auto& outgoing = camera.outgoing;
                const float strength = link.angularEffectStrength;
                // 2026-12-15：一个光谱行在本波段的（等效反射率, 太阳中红外项）；单一行（原路径）与逐体元光谱行共用。
                const auto bandTerms = [&](std::size_t spectralRow) {
                const float rho = optics.at(spectralRow * bandCount + band).reflectance;
                const float directWeight = optics::backgroundReflectanceWeight(rho, solar, outgoing, up, strength);
                const float skyWeight = optics::backgroundReflectanceWeight(rho, up, outgoing, up, strength);
                float reflectance = rho, solarTerm = 0.0f;
                if (wavelengthUm(wave) > 2.5f) {
                    if (strength > 0.0f) reflectance = optics::surfaceThermalReflectance(rho, 0.0f, outgoing, up, strength);
                    const auto mw = optics::voxelEbThermalSolar(wave, meteo.Rin, split.directFraction, sunlit);
                    solarTerm = (skyWeight * mw.y + directWeight * mw.x * projection) / 3.14159265358979323846f;
                } else {
                    // 光学反射率的分母是本波段水平面总辐照，不是宽带直射比例。
                    const int nm = static_cast<int>(std::round(wavelengthUm(wave) * 1000.0f));
                    const auto& shape = input->m_unitShortwaveShapes.at(std::clamp(nm - 400, 0, 2000));
                    const float beamShare = shape.direct * split.directFraction;
                    const float diffuseShare = shape.diffuse * (1.0f - split.directFraction);
                    const float total = beamShare + diffuseShare;
                    reflectance = total > 0.0f ? (directWeight * (sunlit ? beamShare * projection : 0.0f) +
                        skyWeight * (diffuseShare + (sunlit ? 0.0f : beamShare))) / total : 0.0f;
                }
                return std::pair<float, float>{reflectance, solarTerm};
                };
                const auto [reflectance, solarTerm] = bandTerms(imageSpectralBase / bandCount);
                const auto correction = sampleAtmosphereLut(atmosphere, wave <= 50.0f ? wave * 1000.0f : wave,
                                                            altitudeKm, observation.vza);
                if (rasterPerVoxel) {
                    // 2026-12-15：逐体元光谱行（逐列土壤含水量的 BSM 变体）。
                    std::map<std::size_t, std::pair<float, float>> terms;
                    for (const auto& [row, unused] : rowAbsorption) { (void)unused; terms[row] = bandTerms(row); }
                    voxelReflectance.resize(links.size());
                    voxelSolar.resize(links.size());
                    for (std::size_t i = 0; i < links.size(); ++i) {
                        const auto& t = terms.at(voxelRow(i));
                        voxelReflectance[i] = t.first;
                        voxelSolar[i] = t.second;
                    }
                }
                renderSoilBand(camera, image.data() + band * pixels, wave, reflectance, solarTerm, meteo, sunlit,
                    scene->isTemperature, environmentTemperature, correction, results, radiances, values, threads,
                    rasterPerVoxel ? &voxelReflectance : nullptr, rasterPerVoxel ? &voxelSolar : nullptr);
            }
            if (!input->writeTIFData(scene->projectDir, image.data(), scene->imageSize.x, scene->imageSize.y,
                    static_cast<int>(bandCount), observation, meteo.t, atmosphere.enabled ? "_v_a" : "_v", -1, false, names))
                throw std::runtime_error("VoxelEB native CPU GeoTIFF output failed");
            if ((project.microwavexml.enabled || project.radarxml.enabled) &&
                scene->m_voxelio && scene->m_meshio && scene->m_instanceio) {
                try {
                    const std::size_t nVox = scene->m_voxelio->voxellinks.size();
                    std::vector<histream::mw3d::VoxelTempState> mwTemps(nVox);
                    for (std::size_t idx = 0; idx < nVox; ++idx) {
                        const auto& r = perVoxel ? results[idx] : results.front();  // 2026-12-15：perVoxel（流场或逐列栅格）
                        mwTemps[idx] = {r.state.sunlitK, r.state.shadedK, sunlit ? 1.0f : 0.0f};
                    }
                    const auto kinds = histream::mw3d::classifyVoxelMeshes(*scene->m_meshio, project.propxmls);
                    histream::mw3d::VoxelSceneView viewData;
                    viewData.grid = scene->m_voxelio->nanoHandle.grid<int32_t>();
                    viewData.voxels = &scene->m_voxelio->voxellinks;
                    viewData.meshes = &scene->m_meshio->meshLinks;
                    viewData.instances = &scene->m_instanceio->instanceLinks;
                    viewData.canopies = &scene->m_meshio->canopies;
                    viewData.soilsets = &scene->m_meshio->soilsets;
                    viewData.voxelTemps = &mwTemps;
                    if (!voxelMoisture.empty()) viewData.voxelSoilMoisture = &voxelMoisture;  // 2026-12-15：逐体元水柱 / 三维栅格参数的表层含水量
                    viewData.meshKindOverrides = &kinds;
                    viewData.bsmSmc = scene->m_meshio->bsm.SMC;
                    viewData.voxelSizeXzy = scene->voxelSize_XZY;
                    viewData.voxelLengthM = scene->stepsize_surface;
                    const auto sensor = geometry.createSensor(scene->voxelSize_XZY, scene->voxelOrigin_XZY, observation.vza, observation.vaa);
                    Eigen::VectorXd cx, cy;
                    geometry.orthcorrect(scene, observation.vza, observation.vaa, cx, cy);
                    histream::mw3d::VoxelViewRequest req;
                    req.sensor = sensor;
                    req.width = scene->imageSize.x;
                    req.height = scene->imageSize.y;
                    req.perspective = false;
                    req.orthCx = cx;
                    req.orthCy = cy;
                    req.angle = observation;
                    req.time = meteo.t;
                    req.kpos = -1;
                    req.outputDir = scene->projectDir;
                    req.threads = threads;
                    if (project.microwavexml.enabled &&
                        !histream::mw3d::renderAndWriteVoxelMicrowave(viewData, project.microwavexml, req, *input))
                        std::cerr << "VoxelEB CPU soil node " << node << ": warning: passive microwave GeoTIFF output failed\n";
                    if (project.radarxml.enabled &&
                        !histream::mw3d::renderAndWriteVoxelRadar(viewData, project.radarxml, req, *input))
                        std::cerr << "VoxelEB CPU soil node " << node << ": warning: active radar GeoTIFF output failed\n";
                } catch (const std::exception& error) {
                    std::cerr << "VoxelEB CPU soil node " << node << ": warning: microwave/radar output failed (" << error.what() << ")\n";
                }
            }
        }

        if (airflow) airflow->write(*scene, meteo);
        writeNativeScattering(diagnosticDir, node, 0, activeCount, false);
        writeNodeDiagnostic(diagnosticDir, node, meteo, soil.method, sunlit, results[sample],
            sample, activeCount, fluidSteps, residuals, maximum, convergence);
        checkpoint.commit(node, results, exitCode);
        lastSunlit = sunlit;
        ranNode = true;
        const auto processed = static_cast<long long>(node) - checkpoint.firstNode() + 1;
        const auto total = scene->endTimeNode - checkpoint.firstNode();
        std::cout << "PROGRESS\t" << (processed * 100 / total) << "\tVoxelEB CPU soil node " << processed << '/' << total << std::endl;
        return true;
    });
    // 2026-12-15：最后节点的逐体元温度交给体元主动传感器（与本函数被动微波/主动微波同一构建）。
    if (finalTemps && ranNode) {
        const std::size_t nVox = links.size();
        finalTemps->resize(nVox);
        for (std::size_t idx = 0; idx < nVox; ++idx) {
            const auto& r = perVoxel ? results[idx] : results.front();  // 2026-12-15：perVoxel（流场或逐列栅格）
            (*finalTemps)[idx] = {r.state.sunlitK, r.state.shadedK, lastSunlit ? 1.0f : 0.0f};
        }
    }
    if (finalSoilMoisture && ranNode && (field || rasterSoil.active())) *finalSoilMoisture = voxelMoisture;  // 2026-12-15
    return exitCode;
}

} // namespace histream::voxeleb
