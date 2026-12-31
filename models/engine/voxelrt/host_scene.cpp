// VoxelRT 主机场景准备：共用几何、材质和稀疏网格，解析逐列叶片与土壤光谱以及体元温度覆盖。

#include "host_scene.h"

#include "../shared/histream/compo.h"
#include "../shared/geometry/geometry.h"
#include "../shared/geometry/scene.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/voxelmerge_stats.h"
#include "../shared/geometry/surface_raster.h"     // 2026-12-15：三维栅格参数
#include "../voxeleb/cpu_water_optics.h"          // 2026-12-15：逐列 BSM 土壤光谱变体（与 VoxelEB 同一份）

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace histream::voxelrt {
namespace {

// 2026-12-16：逐列叶片 PROSPECT-D 参数（surface_raster.h 的 cab / car / anth / cw / cdm / leafN）→ 湍流植被体元的叶片光谱变体行。
//   对象：湍流植被体元（Type::VEGETATION、冠层 structureType 0、无 HEX，与 applyVegetation 同一判据），且其网格光谱为
//   Prospect 模型。每个体元取所在列的参数：给出的参数按步长量化（kLeafStep，夹到有效范围），未给出 / nodata 的取该网格
//   光谱自己的 fp（Car / Anth 工程不给，为 0）；量化后与网格光谱参数完全相同时不建变体（直接用网格光谱，逐位相同）。
//   相同的（网格光谱, 参数）只算一次 PROSPECT（Compo::resolveSpectrals，与网格光谱同一实现），变体行追加到 spectrals 末尾，
//   rows（scene.voxelSpectralRows，与土壤变体共用；-1 = 网格光谱）写行号。组合超过上限时步长加倍重来（同 PixelEB）。
void assignLeafRows(const FileIO& input, VoxelrtIO& scene, surface_raster::SceneRasters& rasters, double time)
{
    using namespace surface_raster;
    const auto& project = *input.m_pVoxelrtXml;
    auto& mesh = *scene.m_meshio;
    const auto& links = scene.m_voxelio->voxellinks;
    const auto& instances = scene.m_instanceio->instanceLinks;
    const auto& waves = project.sensorxml.waves;
    const auto& grid = rasters.grid();
    const std::size_t bands = waves.size();
    if (bands == 0 || mesh.spectrals.size() % bands || !scene.m_defined) {
        rasters.warn("逐列叶片参数未使用：光谱表布局无效或缺少 PROSPECT 系数");
        rasters.recordLeaf(0, 0, 0, 0);
        return;
    }
    // 体元 → （网格光谱行，该列的参数）。key = {光谱行, 6 个参数的 float 位}。
    using Key = std::array<std::uint32_t, 1 + kLeafParameterCount>;
    struct Item { std::size_t voxel; int spectral; LeafColumn column; };
    std::vector<Item> items;
    std::size_t voxels = 0, nonProspect = 0;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        if (!v.isValid || v.hexId >= 0 || v.instanceId < 0 || std::size_t(v.instanceId) >= instances.size()) continue;
        const auto meshId = instances[std::size_t(v.instanceId)].meshId;
        if (std::size_t(meshId) >= mesh.meshLinks.size()) continue;
        const auto& m = mesh.meshLinks[meshId];
        if (m.type != int(Type::VEGETATION) || m.canopyId < 0 || std::size_t(m.canopyId) >= mesh.canopies.size() ||
            mesh.canopies[std::size_t(m.canopyId)].structureType != 0)
            continue;
        if (!grid.inside(v.voxelId.x, v.voxelId.z)) continue;
        ++voxels;
        const auto column = rasters.leafColumn(grid.column(v.voxelId.x, v.voxelId.z), time);
        if (!column.any()) continue;
        if (m.spectralId < 0 || std::size_t(m.spectralId) >= project.spectralxmls.size() ||
            project.spectralxmls[std::size_t(m.spectralId)].type != spectralType::PROSPECT) {
            ++nonProspect;
            continue;
        }
        items.push_back({i, m.spectralId, column});
    }
    if (voxels == 0)
        rasters.warn("逐列叶片参数未使用：场景中没有湍流植被体元（需要类型 Vegetation、冠层 structureType = canopy 的对象）");
    if (nonProspect)
        rasters.warn(std::to_string(nonProspect) + " 个湍流植被体元的网格光谱不是 Prospect 模型，逐列叶片参数对它们不起作用");

    // 按栅格参数的固定次序读取 PROSPECT 基准值，用于补齐未覆盖的分量。
    const auto ownParameters = [&](int spectral) {
        const auto& fp = project.spectralxmls[std::size_t(spectral)].fp;
        return std::array<float, kLeafParameterCount>{fp.Cab, fp.Car, fp.Anth, fp.Cw, fp.Cdm, fp.N};
    };
    // 保留浮点数的原始位型作为变体键，避免整数数值转换丢失小数。
    const auto bits = [](float value) { std::uint32_t out; std::memcpy(&out, &value, sizeof(out)); return out; };
    constexpr std::size_t kMaxLeafVariants = 20000;
    double factor = 1.0;
    std::map<Key, int> index;  // 键 → 变体序号
    std::vector<int> itemVariant(items.size(), -1);
    for (int attempt = 0; attempt < 10; ++attempt) {
        index.clear();
        for (std::size_t j = 0; j < items.size(); ++j) {
            const auto own = ownParameters(items[j].spectral);
            Key key{};
            key[0] = std::uint32_t(items[j].spectral);
            bool differs = false;
            for (int p = 0; p < kLeafParameterCount; ++p) {
                float value = own[std::size_t(p)];
                const float given = items[j].column.values[p];
                if (std::isfinite(given)) {
                    const double step = kLeafStep[p] * factor;
                    value = float(std::clamp(double(std::llround(double(given) / step)) * step, kLeafMinimum[p], kLeafMaximum[p]));
                    if (value != own[std::size_t(p)]) differs = true;
                }
                key[std::size_t(p) + 1] = bits(value);
            }
            if (!differs) { itemVariant[j] = -1; continue; }  // 与网格光谱参数相同：用网格光谱
            itemVariant[j] = index.try_emplace(key, int(index.size())).first->second;
        }
        if (index.size() <= kMaxLeafVariants) break;
        factor *= 2.0;
    }
    if (factor > 1.0)
        rasters.warn("逐列叶片参数的组合太多，量化步长放宽为原来的 " + std::to_string(int(factor)) + " 倍（Cab " +
                     std::to_string(kLeafStep[0] * factor) + " μg cm⁻²）");

    // 逐变体算 PROSPECT（与网格光谱同一实现 Compo::resolveSpectrals）。
    std::vector<Key> keys(index.size());
    for (const auto& [key, id] : index) keys[std::size_t(id)] = key;
    std::vector<std::vector<Spectral>> spectra(keys.size());
    std::vector<std::string> errors(keys.size());
    #pragma omp parallel for schedule(dynamic, 4)
    for (int id = 0; id < int(keys.size()); ++id) {
        const auto& key = keys[std::size_t(id)];
        try {
            auto material = project.spectralxmls[key[0]];
            float values[kLeafParameterCount];
            for (int p = 0; p < kLeafParameterCount; ++p) std::memcpy(&values[p], &key[std::size_t(p) + 1], sizeof(float));
            material.fp.Cab = values[0];
            material.fp.Car = values[1];
            material.fp.Anth = values[2];
            material.fp.Cw = values[3];
            material.fp.Cdm = values[4];
            material.fp.N = values[5];
            auto resolved = Compo().resolveSpectrals(material, waves, waves, scene.m_defined->m_fluspectCoeff);
            if (resolved.size() != bands) throw std::runtime_error("incomplete PROSPECT spectrum");
            for (const auto& s : resolved)
                if (!(s.reflectance >= 0.f && s.transmittance >= 0.f && s.reflectance + s.transmittance <= 1.00001f))
                    throw std::runtime_error("invalid PROSPECT optical coefficients");
            spectra[std::size_t(id)] = std::move(resolved);
        } catch (const std::exception& e) {
            errors[std::size_t(id)] = e.what();
        } catch (...) {
            errors[std::size_t(id)] = "unknown error";
        }
    }
    std::vector<int> variantRow(keys.size(), -1);
    std::size_t failed = 0;
    mesh.spectrals.reserve(mesh.spectrals.size() + keys.size() * bands);
    for (std::size_t id = 0; id < keys.size(); ++id) {
        if (!errors[id].empty()) {
            if (failed++ == 0) rasters.warn("叶片光谱变体计算失败（" + errors[id] + "），这些体元用网格光谱");
            continue;
        }
        const std::size_t row = mesh.spectrals.size() / bands;
        if (row > std::size_t(INT32_MAX) - 1) break;
        mesh.spectrals.insert(mesh.spectrals.end(), spectra[id].begin(), spectra[id].end());
        variantRow[id] = int(row);
    }
    std::size_t variantVoxels = 0, fallbackVoxels = 0;
    auto& rows = scene.voxelSpectralRows;
    if (!index.empty() && rows.size() != links.size()) rows.assign(links.size(), -1);
    for (std::size_t j = 0; j < items.size(); ++j) {
        if (itemVariant[j] < 0) continue;
        const int row = variantRow[std::size_t(itemVariant[j])];
        if (row < 0) { ++fallbackVoxels; continue; }
        rows[items[j].voxel] = row;
        ++variantVoxels;
    }
    rasters.recordLeaf(voxels, variantVoxels, keys.size() - failed, fallbackVoxels);
    std::cout << "SURFACE_RASTER\tleafSpectrum\tengine=VoxelRT\tvoxels=" << voxels << "\tvariantVoxels=" << variantVoxels
              << "\tvariants=" << (keys.size() - failed) << "\tfallbackVoxels=" << fallbackVoxels << "\tnonProspectVoxels=" << nonProspect
              << std::endl;
}

} // namespace

// 从已解析项目构建主机场景，合并栅格参数并检查体元与网格的关联。
void prepareHostScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry)
{
    if (!input || !input->m_pVoxelrtXml || !scene)
        throw std::invalid_argument("VoxelRT host preparation requires a parsed project and a scene");

    input->readDefined(scene->m_defined);
    if (!Compo().createCompOptical(input, scene)) throw std::runtime_error("VoxelRT could not prepare material optics");

    const auto& project = *input->m_pVoxelrtXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    scene->n_wave = sensor.waves.size();
    scene->n_angle = sensor.viewAngles.size();
    scene->isTemperature = sensor.isTemperature;
    scene->isDisplay = sensor.isDisplay;
    scene->isAlbedo = sensor.isAlbedo;
    scene->isImage = sensor.isImage;
    scene->isRadiationProcess = sensor.isRadiationProcess;
    scene->imageSize = sensor.resolution;
    scene->maxDepth = settings.maxDepth;
    scene->n_sample = settings.n_sample;
    scene->heterogeneousVoxel = settings.heterogeneousVoxel;
    scene->periodicNeighborCount = settings.periodicNeighborCount;
    scene->skyAngularModel = settings.skyAngularModel;  // 2026-12-09 方法选项（决定 #5）
    scene->skyboxEnabled = settings.skyboxEnabled;
    scene->acceleratedRadiationSolver = settings.acceleratedRadiationSolver;
    scene->collisionOrders = settings.voxelCollisionOrders;
    scene->voxelFlags = voxelflags::resolve(settings.voxelDirectionRotation, settings.voxelDirectionRotationBlock,
        settings.voxelEmptySkip, settings.voxelProxyGeometry);

    // Voxelization uses heterogeneousVoxel while extracting the Hex parameters.
    if (!Scene().createPrimObjScene(input, scene)) throw std::runtime_error("VoxelRT could not prepare scene voxels");
    voxelmerge::report(scene, "VoxelRT");
    if (!geometry.createGeometry(input, scene)) throw std::runtime_error("VoxelRT could not prepare camera geometry");

    scene->definedDir = project.definedDir;
    scene->projectDir = project.projectDir;

    // 2026-12-15：三维栅格参数（surface_raster.h；GPU 与原生 CPU 共用本函数）。VoxelRT 没有气象时间，取第一层（或 band）。
    //   植被：逐体元 leafDensity；土壤含水量：逐体元值交给微波（voxelSoilMoisture），并按列含水量给背景 BSM 土壤指定
    //   光谱变体行（voxelSpectralRows；变体行在建 GPU 光谱缓冲之前解析并追加到 spectrals）。2026-12-16：逐列叶片参数给
    //   湍流植被体元指定 PROSPECT 变体行（同一 voxelSpectralRows）。未配置时什么都不做。
    scene->surfaceRasters.reset();
    scene->voxelSoilMoisture.clear();
    scene->voxelSpectralRows.clear();
    scene->voxelTemperatures.clear();
    const double time = std::numeric_limits<double>::quiet_NaN();
    scene->surfaceRasters = surface_raster::prepare(project.scenexml.surfaceRastersJson, project.scenexml.background, *scene, time,
                                                    "VoxelRT");
    if (auto rasters = scene->surfaceRasters) {
        const auto& links = scene->m_voxelio->voxellinks;
        if (rasters->soil()) {
            scene->voxelSoilMoisture = rasters->soilMoisture(time, links, scene->m_instanceio->instanceLinks, scene->m_meshio->meshLinks);
            water_optics::SoilSpectrumVariants variants;
            const double saturation = std::clamp(double(rasters->soilMaximum()), 0.05, 1.0);
            if (variants.reserve(*input, *scene, saturation, 0.01)) {
                water_optics::assignSoilRows(variants, *input, *scene, scene->voxelSoilMoisture, scene->voxelSpectralRows);
                std::cout << "SURFACE_RASTER\tsoilSpectrum\tper-column BSM variants=" << variants.resolvedCount() << '/'
                          << variants.count() << std::endl;
            } else {
                rasters->warn(std::string("土壤光谱不随栅格含水量变化（") + variants.reason() + "），只用于微波");
            }
        }
        // 2026-12-16：逐列叶片 PROSPECT-D 参数 → 湍流植被体元的叶片光谱变体（与土壤变体共用 voxelSpectralRows）。
        if (rasters->leaf()) assignLeafRows(*input, *scene, *rasters, time);
        // 2026-12-16：逐列组分温度 → 逐体元（向阳、背阴）温度覆盖（GPU binding 19 / 原生 CPU materialOf）。
        if (rasters->temperature())
            scene->voxelTemperatures = rasters->componentTemperatures(time, links, scene->m_instanceio->instanceLinks,
                                                                      scene->m_meshio->meshLinks, scene->m_meshio->canopies);
        rasters->writeProducts(project.projectDir, time, rasters->soil() ? &scene->voxelSoilMoisture : nullptr,
                               scene->m_meshio->bsm.SMC,
                               links, scene->m_instanceio->instanceLinks, scene->m_meshio->meshLinks,
                               "VoxelRT");
    }
}

} // namespace histream::voxelrt
