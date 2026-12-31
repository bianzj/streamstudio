// VoxelRT 原生 CPU 辐射传输：准备表面和波段，追踪稀疏体元的直射与逐阶漫射，再对平行视角采样成像。

#include "../shared/io/engine_environment.h"
#include "../voxeleb/cpu_water_input.h" // JSON 头需在 structs.h 定义 N1/N2 宏之前
#include "cpu_voxelrt.h"

#include "../raytracing/cpu_ray_bvh.h"
#include "../raytracing/cpu_ray_sampling.h"
#include "../shared/physics/atmosphere_lut.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/physics/voxel_microwave.h"
#include "../shared/physics/voxel_optics_cpp.h"
#include "../shared/physics/cpu_voxel_transport.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/io/fileio.h"
#include "../shared/geometry/geometry.h"
#include "solar_light.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/physics/cpu_voxel_ray.h"
#include "../voxeleb/cpu_water_optics.h"
#include "../shared/geometry/surface_raster.h"  // 2026-12-15：resolvedLeafDensity
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace histream::voxelrt {
namespace {

constexpr float goldenAngle = 2.39996323f;
constexpr float twoPi = 6.28318530718f;
constexpr int angleCount = voxel::angleCount;
constexpr int angleSetCount = 5;

struct SurfaceBand {
    float reflectance;
    float hapkeBase;
    float sunlitPlanck;
    float shadedPlanck;
    float transmittance;
};

struct Surface {
    glm::vec3 point;
    glm::vec3 normal;
    const MeshLink* material;
    const SurfaceBand* spectrum;
    const Canopy* leaf = nullptr;
    float density = 0.0f;
};

struct WaveBand {
    float wavelength;
    bool thermal;
    float sky;
    float beam;
};

// 将不满足 CPU 传输约束的条件转为带后端标识的参数异常。
void require(bool condition, const char* diagnostic)
{
    if (!condition) throw std::invalid_argument(std::string("VoxelRT native CPU: ") + diagnostic);
}

// 波长大于 50 时按纳米输入转换为微米，否则按微米使用。
float wavelengthUm(float wavelength)
{
    return wavelength > 50.0f ? wavelength / 1000.0f : wavelength;
}

// 按关联的网格材质区分土壤与其他表面，不依赖体元高度。
bool isSoil(const Surface& surface)
{
    return surface.material->type == static_cast<int>(Type::SOIL);
}

// getFacetIdPos / solidSurfaceNormal: OBJ has one state at the centre;
// generated buildings have four wall states then a roof at the same grid id.
const std::array<glm::vec3, 6> faceNormals{{
    {0, 0, 0}, {0, 0, 1}, {0, 0, -1}, {-1, 0, 0}, {1, 0, 0}, {0, 1, 0}
}};

// 由命中轴和法向符号选择连续五面状态中的墙面或屋顶，单状态体元直接用原索引。
std::size_t surfaceIndex(const std::vector<VoxelLink>& voxels, const OccupiedVoxelHit& hit)
{
    const auto base = static_cast<std::size_t>(hit.index);
    if (voxels.at(base).faceId != 1 || hit.axis < 0) return base;
    const int offset = hit.axis == 1 ? 4 : hit.axis == 0 ? (hit.normalSign > 0 ? 3 : 2)
                                                        : (hit.normalSign > 0 ? 0 : 1);
    return base + offset; // The five contiguous states are validated before tracing.
}

// 将多面实体的面状态索引还原为网格基址；土壤保留原索引。
int gridIndex(std::size_t cell, const VoxelLink& voxel, const Surface& surface)
{
    return static_cast<int>(cell) - (voxel.faceId > 0 && !isSoil(surface) ? voxel.faceId - 1 : 0);
}

// 有命中轴时构造带符号的轴向法线，否则使用表面已有法线。
glm::vec3 hitNormal(const Surface& surface, const OccupiedVoxelHit& hit)
{
    if (hit.axis < 0) return surface.normal;
    glm::vec3 normal(0.0f);
    normal[hit.axis] = static_cast<float>(hit.normalSign);
    return normal;
}

// For the image (order 0) include direct/emitted light and all reflected
// orders. The transport recurrence evaluates these terms separately.
float surfaceRadiance(const Surface& surface, const WaveBand& wave, std::size_t band,
                      glm::vec3 normal, glm::vec3 outgoing, glm::vec3 light,
                      float sunlit, float beam, float environment, int order)
{
    const auto& material = surface.spectrum[band];
    const float rho = material.reflectance;
    const float strength = surface.material->angularEffectStrength;
    const bool directional = strength > 0.0f;
    float emissivity = 1.0f - rho;
    if (directional && emissivity > 0.0f && (wave.thermal || order == 0)) {
        // surfaceThermalEmissivity with its direction-independent inverse
        // hemispherical solve hoisted out of the ray loop. Normals are unit.
        const auto wo = optics::surfaceHemisphereDirection(outgoing, normal);
        const float mu = (std::max)(glm::dot(normal, wo), 1.0e-4f);
        emissivity = optics::mix(emissivity, optics::HapkeDirectionalFromBase(mu, material.hapkeBase, 1.0f), strength);
    }
    float value = 0.0f;
    if (order <= 1) {
        if (wave.thermal || order == 0) {
            value = emissivity * optics::mix(material.shadedPlanck, material.sunlitPlanck, sunlit);
        }
        if (beam > 0.0f) {
            const float direct = directional ? optics::backgroundReflectanceWeight(rho, light, outgoing, normal, strength) : rho;
            value += direct * beam;
        }
    }
    if (order != 1) {
        const float diffuse = !directional ? rho : wave.thermal ? 1.0f - emissivity
            : optics::backgroundReflectanceWeight(rho, normal, outgoing, normal, strength);
        value += diffuse * environment;
    }
    return value;
}

using voxel::diffuseDirections;
using voxel::diffuseRotation;

// 按传感器波段顺序构建带单位的影像标签。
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

// 校验平行视角、平坦土壤和传统求解器等 CPU 限制，拒绝不支持的输出和几何配置。
void validateCpuInput(const FileIO& input, bool experimentalOpaqueObjects)
{
    const auto& project = *input.m_pVoxelrtXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    const auto& background = project.scenexml.background;
    require(sensor.projection == Projection::PARALLAL && !settings.isUAVtrave &&
        !sensor.viewAngles.empty() && !stream_engine::environment("STREAM_ENGINE_SENSOR_CAMERA"),
        "requires configured parallel views without a UAV or external camera");
    require(settings.n_sample > 0, "requires a positive sample count");
    require(sensor.isImage && !sensor.isDisplay && !sensor.isAlbedo && !sensor.isProcess &&
        !sensor.isRadiationProcess && !sensor.isEnergyProcess, "supports GeoTIFF image output only");
    // 2026-12-15：LAD 栅格（isLad / ladfile 及三维栅格参数）在 prepareHostScene 里写成逐体元 leafDensity，原生 CPU 同样支持，不再拒绝。
    require(!background.isDEM && background.type == Type::SOIL,
        "requires a flat soil background");
    for (const auto& entity : project.scenexml.primEntities) {
        // 默认接受植被，实验开关另允许建筑和由 OBJ 体元化的土壤。
        const auto supported = [&](Type type) {
            return type == Type::VEGETATION || (experimentalOpaqueObjects && (type == Type::BUILDING || (entity.voxelizeFromObj && type == Type::SOIL)));
        };
        require(supported(entity.type) && std::all_of(entity.types.begin(), entity.types.end(), supported),
            "requires vegetation or experimental opaque objects (voxelCpuExperimentalOpaqueObjects)");
    }
    require(!settings.heterogeneousVoxel && settings.periodicNeighborCount == 0 && !settings.skyboxEnabled,
        "heterogeneous cells, periodic edges and skybox are unavailable");
    require(!settings.acceleratedRadiationSolver, "requires the traditional voxel radiation solver");
    const int flags = voxelflags::resolve(settings.voxelDirectionRotation,
        settings.voxelDirectionRotationBlock, settings.voxelEmptySkip, settings.voxelProxyGeometry);
    require((flags & voxelflags::kHdda) != 0, "requires sparse empty-space skipping enabled");
    require(!sensor.waves.empty(), "requires sensor bands");
    for (const float value : sensor.waves) {
        const float wave = wavelengthUm(value);
        require(std::isfinite(wave) && wave > 0.0f, "requires positive finite wavelengths");
    }
}

namespace {

using ProxyTraversal = voxel::ProxyTraversal<VoxelrtIO, Surface>;

// A solid proxy hit is fully described by its resolved surface state and
// one of six axial normals. Zero means the ray escaped, not surface zero.
struct DiffuseHit {
    static constexpr std::size_t maxStates = 1u << 29;
    std::uint32_t packed = 0;

    // 将状态索引与带符号面编号打包；低三位非零以区别射线逃逸。
    void store(std::size_t state, const OccupiedVoxelHit& hit)
    {
        const unsigned face = 1u + 2u * hit.axis + (hit.normalSign < 0);
        packed = (static_cast<std::uint32_t>(state) << 3u) | face;
    }
    // 右移三位去掉面编码，恢复命中的表面状态索引。
    std::size_t state() const { return packed >> 3u; }
    // 对已命中记录解码低三位，恢复带符号的单位轴向法线。
    glm::vec3 normal() const
    {
        const unsigned face = (packed & 7u) - 1u;
        glm::vec3 n(0.0f);
        n[face / 2u] = (face & 1u) ? -1.0f : 1.0f;
        return n;
    }
};

struct CpuTransport {
    const nanovdb::Int32Grid& grid;
    const ProxyTraversal& rays;
    const std::vector<VoxelLink>& voxels;
    const std::vector<Surface>& surfaces;
    const std::vector<WaveBand>& bands;
    int threads;
    std::vector<float> sun, environment;
    glm::vec3 light;
    float reference;
    bool vegetation = false;

    float transmission(glm::vec3 start, glm::vec3 end) const;
    float integrate(glm::vec3 origin, glm::vec3 direction, glm::vec3 view, int ignored, int order,
                    const std::vector<float>& field, float weight, std::vector<float>& sum) const;

    void prepareSolar(const LightSet& source, int progress);
    void solveDiffuse(const VoxelrtIO& scene, int progress, int span);
    void observe(FileIO& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, const Angle& angle) const;
};

} // namespace

// Material capabilities are only known after host voxelization. Reject them
// before the backend is reported as running so an automatic retry can use
// software Vulkan without dropping the object or substituting a material.
void validateCpuMaterials(const VoxelrtIO& scene)
{
    const auto& materials = *scene.m_meshio;
    const auto n = scene.waves.size();
    require(n > 0, "missing spectral bands");
    for (const auto& mesh : materials.meshLinks) {
        const bool leaf = mesh.type == static_cast<int>(Type::VEGETATION);
        if (leaf) require(materials.canopies.at(mesh.canopyId).structureType < 2, "smoke and fog require Vulkan");
        require(static_cast<std::size_t>(mesh.spectralId) < materials.spectrals.size() / n,
                "surface requires a spectrum for every band");
        for (std::size_t band = 0; band < n; ++band) {
            const auto& m = materials.spectrals[mesh.spectralId * n + band];
            require(m.reflectance >= 0 && m.reflectance <= 1 && m.transmittance >= 0 &&
                    m.reflectance + m.transmittance <= 1.00001f && (leaf || m.transmittance == 0),
                    "invalid leaf spectrum or nonopaque solid");
        }
    }
}

// 准备材质和体元状态，协调 CPU 传输与各视角的观测输出。
void runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, int threads)
{
    const auto& voxels = scene->m_voxelio->voxellinks;
    const auto* grid = scene->m_voxelio->nanoHandle.grid<int32_t>();
    require(grid && !voxels.empty(), "input does not contain any occupied cells");
    const auto water = histream::voxeleb::CpuWaterInput::read(true);  // 2026-12-15：VoxelRT 光谱快照仍只走环境变量
    if (water.enabled) {
        const float theta = float(water.state.theta[0]);
        const bool updated = histream::water_optics::updateSoil(*input, *scene, theta);
        std::cout << "VOXEL_WATER\tsnapshot\tsurface=" << theta << "\tBSM=" << updated << std::endl;
    }
    const auto& meshes = scene->m_meshio->meshLinks;
    const auto& instances = scene->m_instanceio->instanceLinks;
    const auto& spectra = scene->m_meshio->spectrals;
    const auto& temperatures = scene->m_meshio->thermals;
    const std::size_t bandCount = scene->waves.size();
    std::vector<WaveBand> bands;
    for (const float wave : scene->waves) {
        const bool thermal = wavelengthUm(wave) > 2.5f;
        bands.push_back({wave, thermal, 0.0f, 0.0f});
    }
    require(bandCount > 0 && !scene->angles.empty() && scene->n_sample > 0, "missing bands, views or samples");
    require(meshes.size() <= std::numeric_limits<std::size_t>::max() / bandCount, "material table is too large");
    std::vector<SurfaceBand> materials(meshes.size() * bandCount);
    // 2026-12-15：一行材质（某网格 + 某光谱行）。逐列土壤光谱变体（三维栅格参数，scene->voxelSpectralRows）与网格材质同一算法；
    //   2026-12-16 起逐列叶片 PROSPECT 变体（湍流植被体元）同样走这里。
    const auto fillMaterial = [&](SurfaceBand* out, const MeshLink& mesh, std::size_t spectralRow, float sunlit, float shaded) {
        for (std::size_t band = 0; band < bandCount; ++band) {
            const auto& material = spectra.at(spectralRow * bandCount + band);
            const float rho = material.reflectance;
            out[band] = {rho, mesh.angularEffectStrength > 0.0f
                ? optics::HapkeBaseForHemisphericalEmissivity(1.0f - rho, 1.0f) : 0.0f,
                atmospherePlanckRadiance(bands[band].wavelength, sunlit),
                atmospherePlanckRadiance(bands[band].wavelength, shaded), material.transmittance};
        }
    };
    for (std::size_t id = 0; id < meshes.size(); ++id) {
        const auto& mesh = meshes[id];
        require(mesh.angularEffectStrength >= 0.0f && mesh.angularEffectStrength <= 1.0f,
            "surface angular strength must be between zero and one");
        require(static_cast<std::size_t>(mesh.thermalId) < temperatures.size(), "surface requires a thermal material");
        const auto& t = temperatures[mesh.thermalId];
        require(std::isfinite(t.sunlitTemperature) && t.sunlitTemperature > 0.0f &&
            std::isfinite(t.shadedTemperature) && t.shadedTemperature > 0.0f,
            "surface temperature must be positive and finite");
        fillMaterial(materials.data() + id * bandCount, mesh, static_cast<std::size_t>(mesh.spectralId),
                     t.sunlitTemperature, t.shadedTemperature);
    }
    // 2026-12-15：逐列土壤光谱变体行的材质（每个 (网格, 行) 一份），在建 surfaces 之前一次建好（指针保持有效）。
    // 2026-12-16：键加逐体元组分温度（scene->voxelTemperatures，每体元向阳 / 背阴两个值，> 0 时覆盖材质 thermals；
    //   与着色器 voxelTemperature 同一规则）。只有光谱行或温度被覆盖的体元走变体，其余仍用网格材质（逐位不变）。
    const auto& spectralRows = scene->voxelSpectralRows;
    const auto& voxelTemperatures = scene->voxelTemperatures;
    using VariantKey = std::tuple<std::size_t, int, float, float>;  // 网格、光谱行、向阳温度、背阴温度
    // 为光谱或温度覆盖构造变体键；没有覆盖时直接使用网格默认材质。
    const auto variantKey = [&](std::size_t cell, std::size_t meshId, VariantKey& key) {
        const int row = cell < spectralRows.size() ? spectralRows[cell] : -1;
        const float sunlitOverride = 2 * cell + 1 < voxelTemperatures.size() ? voxelTemperatures[2 * cell] : -1.0f;
        const float shadedOverride = 2 * cell + 1 < voxelTemperatures.size() ? voxelTemperatures[2 * cell + 1] : -1.0f;
        if (row < 0 && !(sunlitOverride > 0.0f) && !(shadedOverride > 0.0f)) return false;
        const auto& mesh = meshes.at(meshId);
        const auto& t = temperatures[mesh.thermalId];
        key = VariantKey{meshId, row >= 0 ? row : mesh.spectralId, sunlitOverride > 0.0f ? sunlitOverride : t.sunlitTemperature,
                         shadedOverride > 0.0f ? shadedOverride : t.shadedTemperature};
        return true;
    };
    std::map<VariantKey, std::size_t> variantOffset;
    for (std::size_t cell = 0; cell < voxels.size() && (cell < spectralRows.size() || 2 * cell + 1 < voxelTemperatures.size()); ++cell) {
        VariantKey key;
        if (variantKey(cell, std::size_t(instances.at(voxels[cell].instanceId).meshId), key)) variantOffset.emplace(key, 0);
    }
    std::vector<SurfaceBand> variantMaterials(variantOffset.size() * bandCount);
    {
        std::size_t next = 0;
        for (auto& [key, offset] : variantOffset) {
            offset = next;
            fillMaterial(variantMaterials.data() + next, meshes.at(std::get<0>(key)), static_cast<std::size_t>(std::get<1>(key)),
                         std::get<2>(key), std::get<3>(key));
            next += bandCount;
        }
    }
    // 按变体偏移或默认网格行返回该表面的连续波段数据。
    const auto materialOf = [&](std::size_t cell, std::size_t meshId) -> const SurfaceBand* {
        VariantKey key;
        if (variantKey(cell, meshId, key)) return variantMaterials.data() + variantOffset.at(key);
        return materials.data() + meshId * bandCount;
    };
    std::vector<Surface> surfaces(voxels.size());
    cpu::parallelRanges(voxels.size(), 128, threads, [&](std::size_t begin, std::size_t end) {
        for (auto cell = begin; cell < end; ++cell) {
            const auto& voxel = voxels[cell];
            const auto meshId = instances.at(voxel.instanceId).meshId;
            const auto& mesh = meshes.at(meshId);
            const bool soil = mesh.type == static_cast<int>(Type::SOIL);
            const bool building = mesh.type == static_cast<int>(Type::BUILDING);
            const int face = voxel.faceId;
            if (mesh.type == static_cast<int>(Type::VEGETATION)) {
                const auto& leaf = scene->m_meshio->canopies.at(mesh.canopyId);
                require(voxel.hexId < 0 && leaf.structureType < 2, "HEX, smoke and fog require Vulkan");
                // 2026-12-15：与着色器 ResolveTurbidDensity 同一规则（三维栅格参数的逐体元 LAD，< 0 为无叶）。
                const float density = histream::surface_raster::resolvedLeafDensity(voxel.leafDensity, leaf.density);
                // 2026-12-16：叶片光学经 materialOf 取逐体元光谱行（逐列叶片 PROSPECT 变体；未配置时同网格材质）。
                surfaces[cell] = {glm::vec3(voxel.voxelId) + glm::vec3(0.5f), glm::vec3(0), &mesh,
                                  materialOf(cell, meshId), &leaf, density};
                continue;
            }
            const bool generated = building && face >= 1 && face <= 5;
            require(voxel.hexId < 0 && (generated || (voxel.isValid &&
                ((soil && (face == 5 || face == 0)) || (building && face == 0)))),
                "nonopaque or unsupported surface cell");
            if (generated) {
                const auto offset = static_cast<std::size_t>(face - 1);
                require(cell >= offset && cell - offset + 4 < voxels.size() &&
                    voxels[cell - offset].faceId == 1 && voxels[cell - offset].voxelId == voxel.voxelId &&
                    voxels[cell - offset + 4].faceId == 5 && voxels[cell - offset + 4].voxelId == voxel.voxelId,
                    "invalid wall/roof voxel state layout");
            }
            auto normal = faceNormals[face];
            if (face == 0) normal = glm::length(voxel.normal) > 0.5f ? glm::normalize(voxel.normal) : faceNormals[5];
            const auto point = glm::vec3(voxel.voxelId) + glm::vec3(0.5f) + faceNormals[face] * 0.5f;
            surfaces[cell] = {point, normal, &mesh, materialOf(cell, meshId)};  // 2026-12-15：逐列土壤光谱变体
        }
    });

    require(surfaces.size() <= std::numeric_limits<std::size_t>::max() / bandCount, "spectral field is too large");
    // A project normally has a single sun. Group by exact angles so even
    // interleaved views share one solve without caching several 3D fields.
    std::map<std::pair<float, float>, std::vector<std::size_t>> groups;
    for (std::size_t view = 0; view < scene->angles.size(); ++view) {
        const auto& a = scene->angles[view];
        require(std::isfinite(a.sza) && std::isfinite(a.saa) && std::isfinite(a.vza) && std::isfinite(a.vaa),
            "observation angles must be finite");
        groups[{a.sza, a.saa}].push_back(view);
    }
    const bool objects = !input->m_pVoxelrtXml->scenexml.primEntities.empty();
    const bool vegetation = std::any_of(surfaces.begin(), surfaces.end(), [](const Surface& s) { return s.leaf != nullptr; });
    std::cout << "VOXELRT_CPU\t" << (vegetation ? "turbid canopy" : objects ? "experimental opaque NanoVDB objects" : "flat NanoVDB soil")
              << '\t' << threads << " threads\t" << scene->angles.size() << " views\t" << scene->n_sample
              << " samples\t" << groups.size() << " solar directions" << std::endl;
    std::filesystem::create_directories(scene->projectDir);
    const ProxyTraversal rays(*scene, *grid, objects);
    CpuTransport transport{*grid, rays, voxels, surfaces, bands, threads, {}, {}, {}, 0.0f, vegetation};
    const auto& source = scene->light;
    std::size_t completed = 0;
    for (const auto& group : groups) {
        const auto& angles = group.first;
        const auto& views = group.second;
        const auto sun = transportLight(geometry.createLight(angles.first, angles.second, source.direct, source.diffuse,
            source.solarTemperature, source.skyTemperature, source.Rin));
        const int start = static_cast<int>(15 + 84 * completed / scene->angles.size());
        const int span = static_cast<int>(55 * views.size() / scene->angles.size());
        // 热红外在辐亮度域叠加太阳反射。中波红外谱形、直散比例和晴空标度与 GPU 共源。
        const auto prepare = [&] {
            physical_flow::forBands(bands.size(), [&](std::size_t index) {
                auto& band = bands[index];
                const auto solar = optics::voxelRtThermalSolar(band.wavelength, sun.direct, sun.diffuse, sun.direction, sun.Rin);
                band.sky = band.thermal ? atmospherePlanckRadiance(band.wavelength, sun.skyTemperature) + solar.y : sun.diffuse;
                band.beam = band.thermal ? solar.x : sun.direct;
            });
            transport.prepareSolar(sun, start);
        };
        // CameraManip and FileIO are stateful. Only the independent voxel and
        // pixel ranges run concurrently; one image at a time bounds memory.
        const auto observe = [&] {
            const auto groupEnd = completed + views.size();
            for (const auto view : views) {
                const auto& angle = scene->angles[view];
                std::cout << "OBSERVATION\tvza_" << angle.vza << " vaa_" << angle.vaa
                          << " sza_" << angle.sza << " saa_" << angle.saa << std::endl;
                transport.observe(*input, scene, geometry, angle);
                ++completed;
                std::cout << "PROGRESS\t" << (15 + (84 * completed + 55 * (groupEnd - completed)) / scene->angles.size())
                          << "\tVoxelRT CPU view " << completed << '/' << scene->angles.size() << std::endl;
            }
        };
        physical_flow::runTransfer(prepare, [&] { transport.solveDiffuse(*scene, start, span); }, observe);
    }
    std::cout << "PROGRESS\t100\tVoxelRT CPU complete" << std::endl;
}

namespace {

// 在给定线段上计算植被透过率，使用当前场景的体元格长。
float CpuTransport::transmission(glm::vec3 start, glm::vec3 end) const
{
    return voxel::transmission(grid, surfaces, rays.scene.stepsize_surface, start, end);
}

// order 0: sensor radiance, order 1: sky, direct scattering and emission,
// later orders: scatter only the previous field. Both faces of foliage receive light.
float CpuTransport::integrate(glm::vec3 origin, glm::vec3 direction, glm::vec3 view, int ignored, int order,
                              const std::vector<float>& field, float weight, std::vector<float>& sum) const
{
    const bool image = order == 0;
    const size_t count = bands.size();
    float gap = 1.0f, density = 1, gs = 0.5f, gv = 0.5f, size = 0.2f;
    // 合成太阳与视线的联合透过率；实体命中时不超过两条路径各自的透过率。
    const auto hotspot = [&](float solar, bool solid) {
        if (gap < 0.0001f || solar < 0.0001f) return 0.0f;
        const float ls = -std::log(solar) / gs / density, lv = -std::log(gap) / gv / density;
        if (ls > 999 || lv > 999) return 0.0f;
        if (glm::all(glm::lessThan(glm::abs(light - view), glm::vec3(0.01f))) && std::abs(solar - gap) < 0.01f) return gap;
        const float joint = optics::Hotspot_Kuusk(light, view, ls, lv, density, size, gs, gv);
        return solid ? (std::min)({joint, solar, gap}) : joint;
    };
    const auto hit = rays.walk(origin, direction, image ? 0.001f : 0.00001f, ignored, &surfaces,
        [&](int id, glm::vec3 start, glm::vec3 end) {
            if (id < 0) {
                if (order == 1 && direction.y >= 0) {
                    const float escape = weight * gap * transmission(start, end);
                    for (size_t k = 0; k < count; ++k) sum[k] += escape * bands[k].sky;
                }
                return false;
            }
            const auto& cell = surfaces[id];
            const auto& leaf = *cell.leaf;
            const float trans = transmission(start, end);
            const float intercepted = weight * (1 - trans);
            if (order > 1) {
                const float recollision = optics::calReCor(leaf.lai);
                for (size_t k = 0; k < count; ++k) {
                    const auto& mat = cell.spectrum[k];
                    const float w = std::clamp(mat.reflectance + mat.transmittance, 0.0f, 0.999f);
                    const float q = order == rays.scene.collisionOrders ? (std::min)(recollision * w, 0.9f) : 0.0f;
                    sum[k] += intercepted * gap * 0.5f * w * field[id * count + k] / (1.0f - q);
                }
            } else {
                // The projected leaf area follows the actual ray. Only the
                // phase and Kuusk angles use the nominal sensor direction.
                gv = (std::max)(optics::CanopyProjection(leaf, direction), 1.e-6f);
                if (image) {
                    gs = (std::max)(optics::CanopyProjection(leaf, light), 1.e-6f);
                    density = (std::max)(cell.density, 1.e-6f);
                    size = (std::max)(leaf.hspot * leaf.height, 0.0001f);
                }
                const float joint = image ? hotspot(sun[id], false) : gap * sun[id];
                const float lit = std::clamp(joint / (std::max)(gap, 1.e-6f), 0.0f, 1.0f);
                const auto phase = optics::CanopyPhase(leaf, light, image ? -view : direction);
                for (size_t k = 0; k < count; ++k) {
                    const auto& mat = cell.spectrum[k];
                    const float w = mat.reflectance + mat.transmittance;
                    const float gamma = (std::max)(phase.x * w + phase.y * mat.transmittance, 0.0f);
                    float source = bands[k].beam * gamma / gv * joint;
                    if (image || bands[k].thermal)
                        source += gap * (1 - w) * optics::mix(mat.shadedPlanck, mat.sunlitPlanck, lit);
                    if (image) source += gap * 0.5f * w * field[id * count + k];
                    sum[k] += intercepted * source;
                }
            }
            gap *= trans;
            return gap >= (image ? 0.001f : 0.01f);
        });
    if (!hit) return 1.0f - gap;
    const auto id = surfaceIndex(voxels, *hit);
    const auto& cell = surfaces.at(id);
    const auto normal = hitNormal(cell, *hit);
    const float incidence = (std::max)(glm::dot(normal, light), 0.0f);
    const float solar = incidence > 0 ? sun[id] : 0;
    const float lit = image ? hotspot(solar, true) / (std::max)(gap, 1.e-6f) : solar;
    const float beam = image || glm::dot(direction, normal) < 0 ? incidence * lit : 0.0f;
    for (size_t k = 0; k < count; ++k)
        sum[k] += weight * gap * surfaceRadiance(cell, bands[k], k, normal, -direction, light, lit,
                                                  beam * bands[k].beam, field[id * count + k], order);
    return 1.0f;
}

// 与 GPU gap 同阶段：同一太阳方向的所有波段和视角共用可见度。
void CpuTransport::prepareSolar(const LightSet& source, int progress)
{
    sun.assign(surfaces.size(), 0.0f);
    light = glm::normalize(source.direction);
    reference = (light.y >= minSolarCosine ? source.direct * light.y : 0.0f) + source.diffuse;
    std::cout << "PROGRESS\t" << progress << "\tVoxelRT CPU solar visibility" << std::endl;
    cpu::parallelRanges(surfaces.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
        for (auto cell = begin; cell < end; ++cell) {
            const auto& voxel = voxels[cell];
            if (!voxel.isValid || light.y < minSolarCosine) continue;
            const auto& surface = surfaces[cell];
            // 向太阳追踪遮挡；实体遮挡时返回零，否则保留沿途冠层透过率。
            const auto visible = [&](glm::vec3 origin) {
                if (!vegetation) return rays.trace(origin, light, 0.01f) ? 0.0f : 1.0f;
                float gap = 1.0f;
                const auto hit = rays.walk(origin, light, 0.01f, -1, &surfaces, [&](int, glm::vec3 start, glm::vec3 end) {
                    gap *= transmission(start, end);
                    return gap > 1.e-4f;
                });
                return hit ? 0.0f : gap;
            };
            // The solar pass starts OBJ building rays on the face pierced by
            // the stored normal; without one it tests both the top and sunward side.
            if (voxel.faceId == 0 && !isSoil(surface) && !surface.leaf) {
                if (glm::length(voxel.normal) > 0.5f) {
                    const auto n = glm::abs(surface.normal);
                    sun[cell] = visible(surface.point + surface.normal * (0.5f / (std::max)({n.x, n.y, n.z})));
                } else {
                    float lit = visible(surface.point + glm::vec3(0, 0.5f, 0));
                    if (lit < 1 && light.x * light.x + light.z * light.z > 1.0e-8f) {
                        auto side = surface.point;
                        const int axis = std::abs(light.x) >= std::abs(light.z) ? 0 : 2;
                        side[axis] += light[axis] >= 0.0f ? 0.5f : -0.5f;
                        lit = (std::max)(lit, visible(side));
                    }
                    sun[cell] = lit;
                }
            } else {
                sun[cell] = visible(surface.point);
            }
        }
    });
}

// 按碰撞阶次更新并保留供成像读取的环境场，所有波段共用射线路径。
void CpuTransport::solveDiffuse(const VoxelrtIO& scene, int progress, int span)
{
    const auto bandCount = bands.size();
    const auto fieldSize = surfaces.size() * bandCount;
    const auto directions = diffuseDirections();
    const bool rotate = (scene.voxelFlags & voxelflags::kDirRot) != 0;
    environment.assign(fieldSize, 0.0f);
    std::vector<float> previous(fieldSize), current(fieldSize);
    // Legacy directions are identical at every order. At most one ray per
    // antipodal pair has positive weight, so each cell owns just 5 x 32 hits.
    // Cache a bounded prefix only; all other rays still use exact traversal.
    // Rotated sets are salted by order and must never use this cache.
    constexpr std::size_t hitsPerCell = angleSetCount * (angleCount / 2);
    constexpr std::size_t maxCachedCells = (64u * 1024u * 1024u) / sizeof(DiffuseHit) / hitsPerCell;
    const std::size_t cachedCells = rays.bvh && !vegetation && !rotate && scene.collisionOrders > 1 && surfaces.size() <= DiffuseHit::maxStates
        ? (std::min)(surfaces.size(), maxCachedCells) : 0;
    std::vector<DiffuseHit> cache(cachedCells * hitsPerCell);
    for (int order = 1; order <= scene.collisionOrders; ++order) {
        cpu::parallelRanges(surfaces.size(), 16, threads, [&](std::size_t begin, std::size_t end) {
            std::vector<float> sum(bandCount);
            for (auto cell = begin; cell < end; ++cell) {
                const auto& voxel = voxels[cell];
                if (!voxel.isValid) continue;
                const auto& surface = surfaces[cell];
                const int ignored = gridIndex(cell, voxel, surface);
                const auto id = glm::vec3(voxel.voxelId);
                const float hash = std::sin(glm::dot(id, glm::vec3(12.9898f, 78.233f, 37.719f))) * 43758.5453f;
                const float shift = (hash - std::floor(hash)) * twoPi;
                const auto offset = cell * bandCount;
                std::fill_n(current.begin() + offset, bandCount, 0.0f);
                for (int set = 0; set < angleSetCount; ++set) {
                    std::fill(sum.begin(), sum.end(), 0.0f);
                    const float azimuth = shift + set * goldenAngle;
                    const float cosine = std::cos(azimuth), sine = std::sin(azimuth);
                    const auto rotation = rotate ? diffuseRotation(voxel.voxelId, scene.voxelFlags, order, set, voxel.faceId)
                        : glm::mat3(cosine, 0, -sine, 0, 1, 0, sine, 0, cosine);
                    auto* cached = cell < cachedCells ? cache.data() + cell * hitsPerCell + set * (angleCount / 2) : nullptr;
                    float totalWeight = 0.0f;
                    for (int k = 0; k < angleCount; ++k) {
                        const auto ray = glm::normalize(rotation * directions[k]);
                        const float weight = surface.leaf ? optics::CanopyProjection(*surface.leaf, ray) : glm::dot(surface.normal, ray);
                        if (weight <= 0.0f) continue;
                        totalWeight += weight;
                        if (vegetation) {
                            integrate(surface.point, ray, -ray, surface.leaf ? -1 : ignored, order, previous,
                                      surface.leaf ? 2 * weight : weight, sum);
                            continue;
                        }
                        std::size_t from;
                        glm::vec3 normal;
                        if (cached && order > 1) {
                            const auto& hit = cached[k / 2];
                            if (!hit.packed) continue; // sky contributes only at first order
                            from = hit.state();
                            normal = hit.normal();
                        } else {
                            const auto hit = rays.trace(surface.point, ray, 0.00001f, ignored);
                            if (!hit) {
                                if (order == 1 && ray.y >= 0.0f)
                                    for (std::size_t band = 0; band < bandCount; ++band) sum[band] += weight * bands[band].sky;
                                continue;
                            }
                            from = surfaceIndex(voxels, *hit);
                            normal = hitNormal(surfaces.at(from), *hit);
                            if (cached) cached[k / 2].store(from, *hit);
                        }
                        const auto& emitter = surfaces.at(from);
                        const float incidence = glm::dot(normal, light);
                        const bool sunlit = incidence > 0.0f && sun[from] != 0.0f;
                        // IsSameSide: ray goes toward the emitter, light away
                        // from it. Only reflected sunlight needs this test;
                        // the thermal state still follows solar visibility.
                        const bool sameSide = glm::dot(normal, ray) * incidence < 0.0f;
                        const float beam = sunlit && sameSide ? incidence : 0.0f;
                        for (std::size_t band = 0; band < bandCount; ++band) {
                            sum[band] += weight * surfaceRadiance(emitter, bands[band], band, normal, -ray, light,
                                sunlit, beam * bands[band].beam, previous[from * bandCount + band], order);
                        }
                    }
                    if (totalWeight > 0.0f)
                        for (std::size_t band = 0; band < bandCount; ++band) current[offset + band] += sum[band] / (totalWeight * angleSetCount);
                }
                for (std::size_t band = 0; band < bandCount; ++band) environment[offset + band] += current[offset + band];
            }
        });
        previous.swap(current);
        std::cout << "PROGRESS\t" << (progress + span * order / scene.collisionOrders)
                  << "\tVoxelRT CPU diffuse order " << order << std::endl;
    }

    // Reconstruct the soil environment using the same horizontal
    // tent footprint and sunlit-class boundary as the Vulkan observation pass.
    cpu::parallelRanges(surfaces.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
        auto access = grid.getAccessor();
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
                    if (neighbor < 0 || std::abs(sun.at(neighbor) - sun[cell]) > 0.05f) continue;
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
}

// 在既有辐射场上按视角采样，归集波段信号并生成观测产品。
void CpuTransport::observe(FileIO& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry, const Angle& angle) const
{
    // Geometry::updateAngle uploads Vulkan buffers; the configured parallel
    // branch constructs this same camera without any device operations.
    const auto sensor = geometry.createSensor(scene->voxelSize_XZY, scene->voxelOrigin_XZY, angle.vza, angle.vaa);
    const auto position = glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 0, 1)) +
        glm::vec3((scene->voxelSize_XZY.x + 1) / 2, 0, (scene->voxelSize_XZY.z + 1) / 2);
    const int width = scene->imageSize.x, height = scene->imageSize.y;
    const auto bandCount = bands.size();
    const auto seed = static_cast<std::uint32_t>(scene->setting.frame) * static_cast<std::uint32_t>(scene->n_sample);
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
            float covered = 0;
            // 将像元内偏移转换为相机射线，按命中材质累加各波段信号。
            const auto traceSample = [&](float du, float dv) {
                const float x = (static_cast<float>(u) + du) / width * 2.0f - 1.0f;
                const float y = (static_cast<float>(v) + dv) / height * 2.0f - 1.0f;
                const auto target = sensor.projInverse * glm::vec4(x, y, 1, 1);
                const auto direction = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
                if (vegetation) {
                    covered += integrate(position, direction, glm::normalize(sensor.direction), -1, 0, environment, 1.0f, samples);
                    return;
                }
                const auto hit = rays.trace(position, direction, 0.001f);
                if (!hit) return;
                const auto cell = surfaceIndex(voxels, *hit);
                const auto& surface = surfaces.at(cell);
                if (!rays.bvh && (hit->axis != 1 || hit->normalSign != 1)) return;
                ++covered;
                const auto normal = hitNormal(surface, *hit);
                const float cosine = glm::dot(normal, light);
                const bool sunlit = cosine > 0.0f && sun[cell] != 0.0f;
                const float solar = sunlit ? cosine : 0.0f;
                for (std::size_t band = 0; band < bandCount; ++band)
                    samples[band] += surfaceRadiance(surface, bands[band], band, normal, -direction, light,
                        sunlit, solar * bands[band].beam, environment[cell * bandCount + band], 0);
            };
            // Match voxelrad_image.comp: centre first, then TEA/PCG jitter
            // keyed by pixel only. Keep the accumulation order within a pixel.
            raytracing::PixelSampler sampler(static_cast<std::uint32_t>(pixel), seed, false);
            for (int sample = 0; sample < scene->n_sample; ++sample) {
                sampler.sample(sample);
                const auto jitter = sampler.primary();
                traceSample(jitter[0], jitter[1]);
            }
            int attempts = scene->n_sample;
            if (covered <= 1.0e-3f * attempts) {
                for (int sy = 0; sy < 4; ++sy)
                    for (int sx = 0; sx < 4; ++sx)
                        traceSample((sx + 0.5f) / 4.0f, (sy + 0.5f) / 4.0f);
                attempts += 16;
            }
            if (covered <= 1.0e-3f * attempts) continue;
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

    const auto& project = *input.m_pVoxelrtXml;
    std::vector<AtmosphereCorrection> corrections;
    if (project.atmospherexml.enabled) {
        const float altitude = (std::max)(0.0f, project.sensorxml.position.z) / 1000.0f;
        for (const auto& band : bands) {
            const float nm = band.wavelength <= 50.0f ? band.wavelength * 1000.0f : band.wavelength;
            corrections.push_back(sampleAtmosphereLut(project.atmospherexml, nm, altitude, angle.vza));
        }
    }
    Eigen::VectorXd cx, cy;
    geometry.orthcorrect(scene, angle.vza, angle.vaa, cx, cy);
    std::vector<float> output(image.size());
    cpu::parallelRanges(pixels, 128, threads, [&](std::size_t begin, std::size_t end) {
        for (auto pixel = begin; pixel < end; ++pixel) {
            const auto x = pixel % width, y = pixel / width;
            const auto i = static_cast<int>(x * cx[0] + y * cx[1] + x * y * cx[2] + cx[3]);
            const auto j = static_cast<int>(x * cy[0] + y * cy[1] + x * y * cy[2] + cy[3]);
            if (i < 0 || i >= width || j < 0 || j >= height) continue;
            for (std::size_t band = 0; band < bandCount; ++band) {
                const auto value = image[band * pixels + static_cast<std::size_t>(j) * width + i];
                output[band * pixels + pixel] = corrections.empty() ? value
                    : atmosphereApplyCorrection(value, corrections[band], bands[band].wavelength, scene->isTemperature);
            }
        }
    });
    if (!input.writeTIFData(scene->projectDir, output.data(), width, height, static_cast<int>(bandCount), angle,
                            -1.0f, corrections.empty() ? "_v" : "_v_a", -1, false, bandNames(*scene))) {
        throw std::runtime_error("VoxelRT native CPU GeoTIFF output failed");
    }
    if ((project.microwavexml.enabled || project.radarxml.enabled) &&
        scene->m_voxelio && scene->m_meshio && scene->m_instanceio) {
        try {
            const auto kinds = histream::mw3d::classifyVoxelMeshes(*scene->m_meshio, project.propxmls);
            histream::mw3d::VoxelSceneView view;
            view.grid = &grid;
            view.voxels = &voxels;
            view.meshes = &scene->m_meshio->meshLinks;
            view.instances = &scene->m_instanceio->instanceLinks;
            view.canopies = &scene->m_meshio->canopies;
            view.soilsets = &scene->m_meshio->soilsets;
            view.thermals = &scene->m_meshio->thermals;
            view.meshKindOverrides = &kinds;
            // 2026-12-15：三维栅格参数的逐体元土壤含水量（空 = 材质 / BSM 值，原行为）。
            if (!scene->voxelSoilMoisture.empty()) view.voxelSoilMoisture = &scene->voxelSoilMoisture;
            view.bsmSmc = scene->m_meshio->bsm.SMC;
            view.voxelSizeXzy = scene->voxelSize_XZY;
            view.voxelLengthM = scene->stepsize_surface;
            histream::mw3d::VoxelViewRequest req;
            req.sensor = sensor;
            req.width = width;
            req.height = height;
            req.perspective = false;
            req.orthCx = cx;
            req.orthCy = cy;
            req.angle = angle;
            req.time = -1.0f;
            req.kpos = -1;
            req.outputDir = scene->projectDir;
            req.threads = threads;
            if (project.microwavexml.enabled &&
                !histream::mw3d::renderAndWriteVoxelMicrowave(view, project.microwavexml, req, input))
                std::cerr << "voxelrt cpu: warning: passive microwave GeoTIFF output failed; continuing\n";
            if (project.radarxml.enabled &&
                !histream::mw3d::renderAndWriteVoxelRadar(view, project.radarxml, req, input))
                std::cerr << "voxelrt cpu: warning: active radar GeoTIFF output failed; continuing\n";
        } catch (const std::exception& error) {
            std::cerr << "voxelrt cpu: warning: microwave/radar output failed (" << error.what() << "); continuing\n";
        }
    }
}

} // namespace
} // namespace histream::voxelrt
