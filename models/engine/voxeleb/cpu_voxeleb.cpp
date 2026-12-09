#include "../shared/io/engine_environment.h"
#include "cpu_voxeleb.h"

#include <nlohmann/json.hpp>

#include "../shared/physics/atmosphere_lut.h"
#include "../shared/histream/compo.h"
#include "../shared/physics/energy_convergence.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/io/fileio.h"
#include "../shared/geometry/geometry.h"
#include "../shared/compute/observation_time.h"
#include "../shared/geometry/scene.h"
#include "../shared/physics/shortwave_split.h"
#include "cpu_fluid_lbm.h"
#include "cpu_soil_energy.h"
#include "fluid_raster.h"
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

void require(bool condition, const char* message)
{
    if (!condition) throw std::invalid_argument(std::string("VoxelEB native CPU: ") + message);
}

float wavelengthUm(float wavelength)
{
    return wavelength > 50.0f ? wavelength / 1000.0f : wavelength;
}

bool unitInterval(float value)
{
    return value >= 0.0f && value <= 1.0f;
}

float soilMoisture(float value)
{
    return value > 1.0f ? value * 0.01f : value;
}

const MeshLink& backgroundMaterial(const VoxelebIO& scene)
{
    return scene.m_meshio->meshLinks.at(0);
}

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

std::vector<int> imageSoilVoxels(std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, int threads)
{
    const auto& grid = *scene->m_voxelio->nanoHandle.grid<int32_t>();
    const int width = scene->imageSize.x, height = scene->imageSize.y;
    const auto pixels = static_cast<std::size_t>(width) * height;
    std::vector<int> coverage(pixels, -1);
    const auto& angle = scene->angles.front();
    Eigen::VectorXd cx, cy;
    geometry.orthcorrect(scene, angle.vza, angle.vaa, cx, cy);
    const auto origin = glm::vec3(scene->sensor.viewInverse * glm::vec4(0, 0, 0, 1)) +
        glm::vec3((scene->voxelSize_XZY.x + 1) / 2, 0, (scene->voxelSize_XZY.z + 1) / 2);

    const auto covered = [&](double x, double y) {
        const glm::vec4 target = scene->sensor.projInverse * glm::vec4(2.0 * x / width - 1.0, 2.0 * y / height - 1.0, 1, 1);
        const auto direction = glm::normalize(glm::vec3(scene->sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
        const auto hit = voxelrt::traceOccupiedVoxel(grid, {{origin.x, origin.y, origin.z}, {direction.x, direction.y, direction.z}, 0.001});
        return hit && hit->axis == 1 && hit->normalSign == 1 ? hit->index : -1;
    };

    cpu::parallelRanges(pixels, 64, threads, [&](std::size_t begin, std::size_t end) {
        for (auto pixel = begin; pixel < end; ++pixel) {
            const auto x = pixel % width, y = pixel / width;
            const int i = static_cast<int>(x * cx[0] + y * cx[1] + x * y * cx[2] + cx[3]);
            const int j = static_cast<int>(x * cy[0] + y * cy[1] + x * y * cy[2] + cy[3]);
            if (i < 0 || i >= width || j < 0 || j >= height) continue;
            int surface = covered(i + 0.5, j + 0.5);
            for (int v = 0; surface < 0 && v < 4; ++v)
                for (int u = 0; surface < 0 && u < 4; ++u)
                    surface = covered(i + (u + 0.5) / 4, j + (v + 0.5) / 4);
            coverage[pixel] = surface;
        }
    });
    return coverage;
}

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
    FlatSoilAirflow(const VoxelebIO& scene, const FluidXml& config, int threads)
        : m_config(config), m_direction(glm::radians(config.windDirection)),
          m_soilCell(scene.m_voxelio->voxellinks.size(), noCell)
    {
        require(std::isfinite(config.outputHeight) && std::isfinite(m_direction),
            "requires finite fluid output height and wind direction");
        const float spacing = (std::max)(0.1f, config.voxelSize);
        m_parameters.spacing = {spacing, spacing, spacing};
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

    int advance(const Meteo& weather, const std::vector<SoilState>& prior, int threads)
    {
        std::vector<std::array<float, 2>> surfaces(prior.size());
        for (std::size_t i = 0; i < prior.size(); ++i) surfaces[i] = {prior[i].sunlitK, prior[i].shadedK};
        const int steps = substeps(weather);
        std::fill(m_background.begin(), m_background.end(), background(weather));
        m_parameters.ambientWind = wind(weather.u);
        m_parameters.timestep = (std::max)(0.1f, weather.dTime) / steps;
        for (int step = 0; step < steps; ++step) m_lattice->step(m_parameters, m_background, surfaces, threads);
        return steps;
    }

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
    static FluidScalars background(const Meteo& weather) { return {weather.Ta + 273.15f, 0.0f, weather.ea}; }
    FluidVector wind(float speed) const { return {speed * std::sin(m_direction), 0.0f, speed * std::cos(m_direction)}; }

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
    std::unique_ptr<CpuFluidLattice> m_lattice;
};

} // namespace

void prepareCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry)
{
    const auto& project = *input->m_pVoxelebXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    const auto& background = project.scenexml.background;
    const auto& terrain = background.terrainEnvironment;
    require(project.scenexml.primEntities.empty() && background.type == Type::SOIL && !background.isDEM && !background.isLad &&
        background.angularEffectStrength == 0.0f, "requires flat Lambertian soil without objects, LAD or terrain");
    require(!terrain.airEnabled && !terrain.soilEnabled && terrain.co2ValleyExcess == 0.0f &&
        !settings.urbanCanyon,
        // 2026-12-08 公式统一（规范 §1.23）：MOST 缺省开，CPU 回退也支持（平坦土壤即场景，见 cpu_soil_energy.cpp）。
        "requires meteorology without urban or terrain exchange");
    require(project.fluidxml.enabled || (!project.fluidxml.localExchange && !project.fluidxml.outputWind &&
        !project.fluidxml.outputAirTemperature), "requires fluid.enabled for local exchange or fluid output");
    require(!settings.heterogeneousVoxel && settings.periodicNeighborCount == 0 && !settings.skyboxEnabled &&
        !settings.acceleratedRadiationSolver && !project.atmospherexml.enabled,
        "requires traditional radiation without heterogeneous cells, periodic edges, skybox or atmosphere correction");
    require(sensor.projection == Projection::PARALLAL && sensor.viewAngles.size() == 1 && !settings.isUAVtrave &&
        settings.n_sample == 1 && !stream_engine::environment("STREAM_ENGINE_SENSOR_CAMERA") && !stream_engine::environment("STREAM_ENGINE_OBSERVER_MANIFEST"),
        "requires one configured parallel view and one sample without UAV, external camera or observer capture");
    require(sensor.isImage && !sensor.isDisplay && !sensor.isAlbedo && !sensor.isProcess &&
        !sensor.isRadiationProcess && !sensor.isEnergyProcess, "supports GeoTIFF image output only");
    // 2026-12-08 参数统一：Tsold 有效范围由 220–373 K 改为统一的 175–380 K（与 GPU、牛顿限幅一致）。
    require(project.meteoxml.meta.Tsold >= 175.0f && project.meteoxml.meta.Tsold <= 380.0f,
        "meteo.Tsold must be between 175 and 380 K");
    require(!sensor.waves.empty(), "requires sensor bands");
    for (const float wavelength : sensor.waves) {
        const float wave = wavelengthUm(wavelength);
        require(std::isfinite(wave) && ((wave >= 0.4f && wave <= 2.4f) || wave >= 6.0f),
            "supports optical bands from 400 through 2400 nm and thermal bands from 6 micrometres");
    }

    input->readDefined(scene->m_defined);
    Compo().createCompProperty(input, scene);
    if (!Scene().createPrimObjScene(input, scene) || !geometry.createGeometry(input, scene))
        throw std::runtime_error("VoxelEB native CPU could not prepare scene geometry");
    require(scene->imageSize.x > 0 && scene->imageSize.y > 0 && scene->m_voxelio->nanoHandle.grid<int32_t>() &&
        !scene->m_voxelio->voxellinks.empty(), "invalid image dimensions or empty soil grid");
    const auto& link = backgroundMaterial(*scene);
    const auto& soil = scene->m_meshio->soilsets.at(link.bioId);
    require((soil.method == 0 || soil.method == 2) && soil.brdfModel == 0 && std::isfinite(soil.rss) && soil.rss >= 0.0f &&
        unitInterval(soilMoisture(soil.smc)) && std::isfinite(soil.cs) && soil.cs > 0.0f &&
        std::isfinite(soil.rhos) && soil.rhos > 0.0f && std::isfinite(soil.lambdas) && soil.lambdas >= 0.0f &&
        std::isfinite(soil.Tsoil) && soil.Tsoil > -100.0f && soil.Tsoil < 100.0f,
        "requires valid Lambertian soil properties and thermal storage method 0 or 2");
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
    scene->startTimeNode = project.meteoxml.startTimeNode;
    scene->endTimeNode = project.meteoxml.endTimeNode;
    scene->projectDir = project.projectDir;
    scene->isTemperature = sensor.isTemperature;
    input->readMeteo(scene->m_defined, scene->n_node, scene->meteos, scene->atomconds);
    validateWeather(*scene);
}

int runCpuSoilScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry, int threads)
{
    using namespace stream_engine;
    const auto& project = *input->m_pVoxelebXml;
    const auto& link = backgroundMaterial(*scene);
    const auto& soil = scene->m_meshio->soilsets.at(link.bioId);
    const auto& fixed = scene->m_meshio->fixedSpectrals;
    const auto& optics = scene->m_meshio->spectrals;
    const auto spectralBase = static_cast<std::size_t>(link.spectralId) * (shortwaveBands + 1);
    // 2026-12-08 公式统一（规范 §1.14、§1.16）：rss 缺省 Sellers 1992、热物性缺省 Johansen（与 GPU fluid_coupling.glsl
    // localSoilResistance / localSoilThermal、FacetEB、STREAM 同一共用库函数）；rssMethod / thermalMethod = 0 时用材质常数。
    const float moisture = soilMoisture(soil.smc);
    const float saturated = std::clamp(soil.SatWater > 1.0f ? soil.SatWater * 0.01f : soil.SatWater, 0.05f, 1.0f);
    float surfaceResistance = soil.rss, conductivity = soil.lambdas, density = soil.rhos;
    if (soil.rssMethod != 0)
        surfaceResistance = static_cast<float>(stream::unified::sellersSoilResistance(double(moisture), double(saturated)));
    if (soil.thermalMethod != 0) {
        const auto thermal = stream::unified::johansenSoilThermal(double(saturated), double(moisture));
        if (std::isfinite(thermal.conductivity) && thermal.conductivity > 0.0 && thermal.volumetricCapacity > 0.0) {
            conductivity = static_cast<float>(thermal.conductivity);
            density = static_cast<float>(thermal.volumetricCapacity / (std::max)(double(soil.cs), 1.0));
        }
    }
    // 2026-12-09 方法选项（决定 #7）：soilBottomBoundary = fixedTemperature → 土柱底部固定为材质 Tsoil。
    const SoilMaterial material{soil.method, 1.0f - fixed.at(spectralBase + shortwaveBands).reflectance,
        surfaceResistance, moisture, soil.cs, density, conductivity, soil.Tsoil,
        project.settingxml.soilBottomBoundary == static_cast<int>(stream::unified::SoilBottomBoundary::fixedTemperature)};

    float directAbsorption = 0.0f, diffuseAbsorption = 0.0f;
    for (std::size_t band = 0; band < shortwaveBands; ++band) {
        const auto& shape = input->m_unitShortwaveShapes.at(band);
        const float absorptance = 1.0f - fixed.at(spectralBase + band).reflectance;
        directAbsorption += shape.direct * 0.001f * absorptance;
        diffuseAbsorption += shape.diffuse * 0.001f * absorptance;
    }

    const auto coverage = imageSoilVoxels(scene, geometry, threads);
    const auto names = bandNames(*scene);
    const auto bandCount = scene->waves.size();
    require(coverage.size() <= std::numeric_limits<std::size_t>::max() / bandCount, "image bandwidth exceeds host address space");
    std::vector<float> image(coverage.size() * bandCount);
    std::unique_ptr<FlatSoilAirflow> airflow;
    if (project.fluidxml.enabled) airflow = std::make_unique<FlatSoilAirflow>(*scene, project.fluidxml, threads);
    const auto& links = scene->m_voxelio->voxellinks;
    const auto activeCount = static_cast<std::size_t>(std::count_if(links.begin(), links.end(),
        [](const VoxelLink& voxel) { return voxel.isValid; }));
    // Flat soil without airflow shares one solution across its active surface voxels.
    const auto solveCount = airflow ? links.size() : std::size_t{1};
    const auto active = [&](std::size_t surface) { return airflow ? links[surface].isValid != 0 : activeCount > 0; };
    std::vector<SoilState> states(solveCount, initialSoilState(project.meteoxml.meta.Tsold, soil.Tsoil));
    std::vector<SoilNodeResult> results(solveCount);
    const auto diagnosticDir = std::filesystem::path(scene->projectDir) / "diagnostics";
    std::filesystem::create_directories(diagnosticDir);

    std::cout << "VOXELEB_CPU\tflat Lambertian soil\tmethod=" << soil.method << '\t' << threads << " threads";
    if (airflow) std::cout << "\tfluid=D3Q19\tlocalExchange=" << project.fluidxml.localExchange;
    std::cout << std::endl;
    const double maximum = project.settingxml.maxUnconvergedFraction;
    int exitCode = 0;
    for (int node = scene->startTimeNode; node < scene->endTimeNode; ++node) {
        const auto& meteo = scene->meteos[node];
        scene->meteo = meteo;
        auto& angle = scene->angles.front();
        Geometry::updateSolarAngle(scene, angle);
        const auto& measured = input->m_meteoMeasuredSplit.at(node);
        const auto split = shortwave_split::split(project.lightxml.diffuseFractionMode, project.lightxml.direct,
            meteo.Rin, angle.sza, static_cast<int>(std::floor(meteo.t)), measured[0], measured[1]);
        const bool sunlit = std::cos(static_cast<double>(angle.sza) * 0.017453292519943295) > solarCutoff;
        const float beam = meteo.Rin * split.directFraction * directAbsorption;
        const float sky = meteo.Rin * (1.0f - split.directFraction) * diffuseAbsorption;
        const SoilWeather weather{meteo.Ta, meteo.ea, meteo.p, meteo.u, meteo.z,
            sunlit ? beam : 0.0f, sky + (sunlit ? 0.0f : beam), meteo.Rli, meteo.dTime, sunlit,
            project.settingxml.stabilityCorrection, project.settingxml.heatRoughnessKb};
        const int fluidSteps = airflow ? airflow->advance(meteo, states, threads) : 0;
        cpu::parallelRanges(solveCount, 32, threads, [&](std::size_t begin, std::size_t end) {
            for (auto surface = begin; surface < end; ++surface) {
                if (!active(surface)) continue;
                auto localWeather = weather;
                const float localResistance = airflow ? airflow->soilForcing(surface, localWeather) : 0.0f;
                results[surface] = solveSoilNode(localWeather, material, states[surface], localResistance);
            }
        });
        SoilResidualSummary residuals;
        std::size_t firstFailed = 0, largestResidual = solveCount;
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
            const auto represented = airflow ? std::size_t{1} : activeCount;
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
        for (std::size_t surface = 0; surface < solveCount; ++surface) {
            if (active(surface)) states[surface] = results[surface].state;
        }

        const float environmentTemperature = std::pow(meteo.Rli / broadbandStefan, 0.25f) * 100.0f;
        const auto imageSpectralBase = static_cast<std::size_t>(link.spectralId) * bandCount;
        std::vector<float> values(solveCount);
        for (std::size_t band = 0; band < bandCount; ++band) {
            const float wave = scene->waves[band];
            const float reflectance = optics.at(imageSpectralBase + band).reflectance;
            if (wavelengthUm(wave) > 2.5f) {
                const float reflected = reflectance * (meteo.Rli > 0.0f ? atmospherePlanckRadiance(wave, environmentTemperature) : 0.0f);
                cpu::parallelRanges(solveCount, 128, threads, [&](std::size_t begin, std::size_t end) {
                    for (auto surface = begin; surface < end; ++surface) {
                        const auto& state = states[surface];
                        const float kelvin = sunlit ? state.sunlitK : state.shadedK;
                        const float value = (1.0f - reflectance) * atmospherePlanckRadiance(wave, kelvin) + reflected;
                        values[surface] = scene->isTemperature ? atmosphereInversePlanckTemperature(wave, value) : value;
                    }
                });
            } else {
                std::fill(values.begin(), values.end(), meteo.Rin > 1.0e-3f ? reflectance : 0.0f);
            }
            cpu::parallelRanges(coverage.size(), 256, threads, [&](std::size_t begin, std::size_t end) {
                const auto offset = band * coverage.size();
                for (auto pixel = begin; pixel < end; ++pixel) {
                    const auto surface = coverage[pixel];
                    image[offset + pixel] = surface < 0 || !links[surface].isValid ? 0.0f : values[airflow ? surface : 0];
                }
            });
        }
        if (!input->writeTIFData(scene->projectDir, image.data(), scene->imageSize.x, scene->imageSize.y,
                static_cast<int>(bandCount), angle, meteo.t, "_v", -1, false, names))
            throw std::runtime_error("VoxelEB native CPU GeoTIFF output failed");

        if (airflow) airflow->write(*scene, meteo);
        writeNodeDiagnostic(diagnosticDir, node, meteo, soil.method, sunlit, results[sample],
            sample, activeCount, fluidSteps, residuals, maximum, convergence);
        const auto processed = static_cast<long long>(node) - scene->startTimeNode + 1;
        const auto total = scene->endTimeNode - scene->startTimeNode;
        std::cout << "PROGRESS\t" << (processed * 100 / total) << "\tVoxelEB CPU soil node " << processed << '/' << total << std::endl;
    }
    return exitCode;
}

} // namespace histream::voxeleb
