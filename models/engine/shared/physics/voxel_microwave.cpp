// ==========================================================================
// 文件：voxel_microwave.cpp
// 功能：体元三维被动微波亮温与主动雷达后向散射成像实现（VoxelRT / VoxelEB 的 GPU 与 CPU 路径共用）。
// 详见 voxel_microwave.h。
// ==========================================================================

#include "voxel_microwave.h"
#include "cpu_voxel_ray.h"
#include "../compute/cpu_executor.h"
#include "../io/fileio.h"
#include "../../raytracing/cpu_ray_sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <omp.h>

namespace histream::mw3d {
// 体元解析辅助（面元单元、网格→实例→网格体、类别、LAD、温度、土壤水分、表面法向）：被动/主动微波与
// 激光雷达、毫米波雷达点云（voxel_active.cpp）共用，声明见 voxel_microwave.h。
namespace voxelscene {

constexpr std::array<glm::vec3, 6> kFaceNormals{{
    {0, 0, 0}, {0, 0, 1}, {0, 0, -1}, {-1, 0, 0}, {1, 0, 0}, {0, 1, 0}
}};

// 从射线命中索引解析用于表面散射的体元单元。
std::size_t resolveSurfaceCell(const std::vector<VoxelLink>& voxels, const voxelrt::OccupiedVoxelHit& hit)
{
    const auto base = static_cast<std::size_t>(hit.index);
    if (base >= voxels.size()) return voxels.size();
    if (voxels[base].faceId != 1 || hit.axis < 0) return base;
    const int offset = hit.axis == 1 ? 4 : hit.axis == 0 ? (hit.normalSign > 0 ? 3 : 2)
                                                         : (hit.normalSign > 0 ? 0 : 1);
    const auto resolved = base + static_cast<std::size_t>(offset);
    return resolved < voxels.size() ? resolved : base;
}

// 沿体元和实例链接查找网格编号，失效引用返回负值。
int meshIdForVoxel(const VoxelSceneView& scene, std::size_t cell)
{
    if (!scene.voxels || !scene.instances || cell >= scene.voxels->size()) return -1;
    const int inst = (*scene.voxels)[cell].instanceId;
    if (inst < 0 || static_cast<std::size_t>(inst) >= scene.instances->size()) return -1;
    const int mid = (*scene.instances)[static_cast<std::size_t>(inst)].meshId;
    if (!scene.meshes || mid < 0 || static_cast<std::size_t>(mid) >= scene.meshes->size()) return -1;
    return mid;
}

// 优先应用显式网格类别覆盖，再根据材质信息判别表面类型。
SurfaceKind classifyVoxel(const VoxelSceneView& scene, int meshId)
{
    if (scene.meshKindOverrides && meshId >= 0 &&
        static_cast<std::size_t>(meshId) < scene.meshKindOverrides->size()) {
        return (*scene.meshKindOverrides)[static_cast<std::size_t>(meshId)];
    }
    const auto& mesh = (*scene.meshes)[static_cast<std::size_t>(meshId)];
    if (mesh.type == static_cast<int>(Type::SOIL)) return SurfaceKind::Soil;
    if (mesh.type == static_cast<int>(Type::VEGETATION)) return SurfaceKind::Vegetation;
    if (mesh.type == static_cast<int>(Type::WATER)) return SurfaceKind::Water;
    if (mesh.type == static_cast<int>(Type::BUILDING)) {
        if (scene.soilsets && mesh.bioId >= 0 &&
            static_cast<std::size_t>(mesh.bioId) < scene.soilsets->size() &&
            (*scene.soilsets)[static_cast<std::size_t>(mesh.bioId)].plateThickness > 0.0f) {
            return SurfaceKind::Metal;
        }
        return SurfaceKind::Building;
    }
    return SurfaceKind::Other;
}

// 从植被类介质中识别烟雾，避免按真实叶片应用散射。
bool isParticipatingSmokeOrFog(const VoxelSceneView& scene, const MeshLink& mesh)
{
    if (mesh.type != static_cast<int>(Type::VEGETATION)) return false;
    if (!scene.canopies || mesh.canopyId < 0 ||
        static_cast<std::size_t>(mesh.canopyId) >= scene.canopies->size()) return false;
    return (*scene.canopies)[static_cast<std::size_t>(mesh.canopyId)].structureType >= 2;
}

// 优先使用几何体元的有效叶面积密度，缺失时查询材质参数。
double voxelLad(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh)
{
    const float geom = (*scene.voxels)[cell].leafDensity;
    if (std::isfinite(geom) && geom > 0.0f) return static_cast<double>(geom);
    if (std::isfinite(geom) && geom < 0.0f) return 0.0;  // 2026-12-15：三维栅格参数标记的无叶体元（冠层高度范围外）
    if (scene.canopies && mesh.canopyId >= 0 &&
        static_cast<std::size_t>(mesh.canopyId) < scene.canopies->size()) {
        return std::max(0.0, static_cast<double>((*scene.canopies)[static_cast<std::size_t>(mesh.canopyId)].density));
    }
    return 0.0;
}

// 获取表面计算所需的开尔文温度，优先读取体元温度状态。
double voxelTemperatureK(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh)
{
    if (scene.voxelTemps && cell < scene.voxelTemps->size()) {
        const auto& st = (*scene.voxelTemps)[cell];
        const bool okLit = std::isfinite(st.sunlitK) && st.sunlitK >= 100.0f && st.sunlitK <= 450.0f;
        const bool okShd = std::isfinite(st.shadedK) && st.shadedK >= 100.0f && st.shadedK <= 450.0f;
        if (okLit && okShd) {
            const double f = (std::isfinite(st.sunlitFraction) && st.sunlitFraction >= 0.0f)
                ? std::clamp(static_cast<double>(st.sunlitFraction), 0.0, 1.0) : 0.5;
            return st.shadedK * (1.0 - f) + st.sunlitK * f;
        }
        if (okLit) return st.sunlitK;
        if (okShd) return st.shadedK;
    }
    if (scene.thermals && mesh.thermalId >= 0 &&
        static_cast<std::size_t>(mesh.thermalId) < scene.thermals->size()) {
        const auto& t = (*scene.thermals)[static_cast<std::size_t>(mesh.thermalId)];
        const bool okLit = std::isfinite(t.sunlitTemperature) && t.sunlitTemperature >= 100.0f && t.sunlitTemperature <= 450.0f;
        const bool okShd = std::isfinite(t.shadedTemperature) && t.shadedTemperature >= 100.0f && t.shadedTemperature <= 450.0f;
        if (okLit && okShd) return 0.5 * (t.sunlitTemperature + t.shadedTemperature);
        if (okLit) return t.sunlitTemperature;
        if (okShd) return t.shadedTemperature;
    }
    return 295.0;
}

// 优先查询逐体元水分，再按场景的土壤参数回退。
double voxelSoilMoisture(const VoxelSceneView& scene, std::size_t cell, const MeshLink& mesh)
{
    if (scene.voxelSoilMoisture && cell < scene.voxelSoilMoisture->size()) {
        const float v = (*scene.voxelSoilMoisture)[cell];
        // 0.8f 转为 double 略大于 0.8；保留这个有效端点并满足介电模型上限。
        if (v >= 0.0f && v <= 0.8f) return std::min(double(v), 0.8);
    }
    if (scene.soilsets && mesh.bioId >= 0 &&
        static_cast<std::size_t>(mesh.bioId) < scene.soilsets->size()) {
        const float v = (*scene.soilsets)[static_cast<std::size_t>(mesh.bioId)].smc;
        if (v >= 0.0f && v <= 0.8f) return std::min(double(v), 0.8);
    }
    const float bsm = scene.bsmSmc;
    if (bsm >= 0.0f && bsm <= 0.8f) return std::min(double(bsm), 0.8);
    return 0.25;
}

// 把命中面方向和场景几何整理为用于局地入射角的法向。
glm::vec3 resolveNormal(const VoxelLink& voxel, const voxelrt::OccupiedVoxelHit& hit, const glm::vec3& rayDir)
{
    glm::vec3 n(0.0f, 1.0f, 0.0f);
    if (voxel.faceId == 0 && glm::length(voxel.normal) > 0.5f) {
        n = glm::normalize(voxel.normal);
    } else if (hit.axis >= 0 && hit.axis < 3) {
        n = glm::vec3(0.0f);
        n[hit.axis] = static_cast<float>(hit.normalSign);
    } else if (voxel.faceId >= 1 && voxel.faceId <= 5) {
        n = kFaceNormals[static_cast<std::size_t>(voxel.faceId)];
    }
    if (glm::dot(n, -rayDir) < 0.0f) n = -n;
    return n;
}

struct VoxelRayState {
    const VoxelSceneView* scene;
    const Config* cfg;
    glm::vec3 rayDir;
    double voxelLengthM;
    double absCosZenith;
    std::size_t bandCount;
    std::vector<double> gamma;
    std::vector<double> tbUp;
    std::vector<double> cumNadirVwc;
    bool hitOpaque{false};
    std::size_t opaqueCell{0};
    int opaqueMeshId{-1};
    voxelrt::OccupiedVoxelHit opaqueHit{};
    bool touchedAny{false};
};

// 处理一次或二次观测射线的体元区间，累计介质影响并判断表面命中。
bool visitPrimaryOrSecondary(void* ctx, const voxelrt::OccupiedVoxelHit& hit, double exitTime)
{
    auto* st = static_cast<VoxelRayState*>(ctx);
    const std::size_t cell = resolveSurfaceCell(*st->scene->voxels, hit);
    const int meshId = meshIdForVoxel(*st->scene, cell);
    if (meshId < 0) return true;
    const auto& mesh = (*st->scene->meshes)[static_cast<std::size_t>(meshId)];
    if (isParticipatingSmokeOrFog(*st->scene, mesh)) return true;

    const SurfaceKind kind = classifyVoxel(*st->scene, meshId);
    st->touchedAny = true;

    if (kind == SurfaceKind::Vegetation) {
        const double segLen = std::max(0.0, exitTime - hit.time) * st->voxelLengthM;
        if (!(segLen > 0.0)) return true;
        const double lad = voxelLad(*st->scene, cell, mesh);
        if (!(lad > 0.0)) return true;
        const double tv = voxelTemperatureK(*st->scene, cell, mesh);
        const double muEff = std::max(st->absCosZenith, 0.05);
        for (std::size_t b = 0; b < st->bandCount; ++b) {
            const auto& band = st->cfg->bands[b];
            // 按天顶等价 VWC 限幅到 maxVwc，与一维 τ–ω 保持严格一致。
            const double rawNadirVwc = lad * segLen * muEff * band.vwcPerLai;
            const double room = std::max(0.0, band.maxVwc - st->cumNadirVwc[b]);
            const double usedNadir = std::min(rawNadirVwc, room);
            st->cumNadirVwc[b] += usedNadir;
            const double pathVwc = usedNadir / muEff;
            const double dTau = band.bFactor * pathVwc;
            if (dTau <= 0.0) continue;
            const double gSeg = std::exp(-dTau);
            st->tbUp[b] += st->gamma[b] * (1.0 - band.omega) * (1.0 - gSeg) * tv;
            st->gamma[b] *= gSeg;
        }
        return true;
    }

    // 命中不透明表面（土壤、水体、建筑、木质、金属等）
    st->hitOpaque = true;
    st->opaqueCell = cell;
    st->opaqueMeshId = meshId;
    st->opaqueHit = hit;
    return false;
}

}  // namespace voxelscene
using namespace voxelscene;

// 预先生成各网格的微波表面分类表，供逐射线查用。
std::vector<SurfaceKind> classifyVoxelMeshes(const MeshIO& meshio,
                                             const std::vector<PropertyXml>& propxmls)
{
    std::vector<SurfaceKind> kinds(meshio.meshLinks.size(), SurfaceKind::Other);
    std::vector<std::string> soilNames(meshio.soilsets.size());
    for (const auto& [name, idx] : meshio.soilsetNames) {
        if (idx >= 0 && static_cast<std::size_t>(idx) < soilNames.size()) soilNames[static_cast<std::size_t>(idx)] = name;
    }
    (void)propxmls;
    for (std::size_t i = 0; i < meshio.meshLinks.size(); ++i) {
        const auto& m = meshio.meshLinks[i];
        // 工程对象给出的类别（与 RayTracing / 面元同一规则：Ship/Vehicle → 金属等）优先；-1（火焰/雾）与未指定按 MeshLink 推断
        // （参与介质由冠层 structureType 判定透明）。
        if (i < meshio.microwaveKinds.size() && meshio.microwaveKinds[i] >= 0 && meshio.microwaveKinds[i] <= 6 &&
            m.type != static_cast<int>(Type::VEGETATION)) {
            kinds[i] = static_cast<SurfaceKind>(meshio.microwaveKinds[i]);
            continue;
        }
        if (m.type == static_cast<int>(Type::SOIL)) kinds[i] = SurfaceKind::Soil;
        else if (m.type == static_cast<int>(Type::VEGETATION)) kinds[i] = SurfaceKind::Vegetation;
        else if (m.type == static_cast<int>(Type::WATER)) kinds[i] = SurfaceKind::Water;
        else if (m.type == static_cast<int>(Type::BUILDING)) {
            bool isMetal = false, isWood = false;
            if (m.bioId >= 0 && static_cast<std::size_t>(m.bioId) < meshio.soilsets.size()) {
                const auto& ss = meshio.soilsets[static_cast<std::size_t>(m.bioId)];
                if (ss.plateThickness > 0.0f) isMetal = true;
                const std::string& nm = soilNames[static_cast<std::size_t>(m.bioId)];
                if (looksLikeMetalName(nm)) isMetal = true;
                if (looksLikeWoodName(nm)) isWood = true;
            }
            kinds[i] = isMetal ? SurfaceKind::Metal : (isWood ? SurfaceKind::Wood : SurfaceKind::Building);
        } else {
            kinds[i] = SurfaceKind::Other;
        }
    }
    return kinds;
}

// 沿观测射线合成介质、表面及天空的被动微波亮温。
bool traceVoxelMicrowaveRay(const VoxelSceneView& scene,
                            const Config& cfg,
                            const glm::vec3& originIndex,
                            const glm::vec3& direction,
                            std::vector<double>& outTb,
                            const std::vector<stream::MicrowaveAtmosphereBand>* atmosphere)
{
    static const std::vector<stream::MicrowaveAtmosphereBand> kNoAtmosphere;
    const auto& atm = atmosphere ? *atmosphere : kNoAtmosphere;
    const std::size_t nb = cfg.bands.size();
    outTb.assign(nb * 2U, std::numeric_limits<double>::quiet_NaN());
    if (!scene.grid || !scene.voxels || !scene.meshes || !scene.instances || nb == 0) return false;

    const glm::vec3 dir = glm::normalize(direction);
    const double vLen = std::max(1.0e-4, static_cast<double>(scene.voxelLengthM));

    VoxelRayState primary;
    primary.scene = &scene;
    primary.cfg = &cfg;
    primary.rayDir = dir;
    primary.voxelLengthM = vLen;
    primary.absCosZenith = std::abs(static_cast<double>(dir.y));
    primary.bandCount = nb;
    primary.gamma.assign(nb, 1.0);
    primary.tbUp.assign(nb, 0.0);
    primary.cumNadirVwc.assign(nb, 0.0);

    voxelrt::IndexRay pRay{
        {originIndex.x, originIndex.y, originIndex.z},
        {dir.x, dir.y, dir.z},
        0.0
    };
    voxelrt::visitVoxelSegments(*scene.grid, pRay, &primary, visitPrimaryOrSecondary);
    if (!primary.touchedAny) return false;

    if (!primary.hitOpaque) {
        // 仅穿过植被冠层未命中地面：上行冠层发射 + 透过天空背景
        for (std::size_t b = 0; b < nb; ++b) {
            const double tb = primary.tbUp[b] + primary.gamma[b] * skyBrightnessAlong(atm, b, cfg.skyBrightnessK, dir.y);
            outTb[2 * b] = tb;
            outTb[2 * b + 1] = tb;
        }
        return true;
    }

    const auto& hitVoxel = (*scene.voxels)[primary.opaqueCell];
    const auto& hitMesh = (*scene.meshes)[static_cast<std::size_t>(primary.opaqueMeshId)];
    const SurfaceKind surfKind = classifyVoxel(scene, primary.opaqueMeshId);
    const glm::vec3 normal = resolveNormal(hitVoxel, primary.opaqueHit, dir);
    const glm::vec3 viewToSensor = -dir;
    const double cosLoc = std::clamp(static_cast<double>(glm::dot(normal, viewToSensor)), 0.0, 1.0);
    const double localIncDeg = std::acos(cosLoc) * (180.0 / stream::kPi);
    const double ts = voxelTemperatureK(scene, primary.opaqueCell, hitMesh);
    const double sm = surfKind == SurfaceKind::Soil ? voxelSoilMoisture(scene, primary.opaqueCell, hitMesh) : 0.25;

    // 二次镜面反射射线：积分沿镜面方向的冠层下行发射 + 相邻不透明表面二次辐射 + 天空背景。
    const glm::vec3 hitPos = originIndex + static_cast<float>(primary.opaqueHit.time) * dir;
    const glm::vec3 reflDir = glm::normalize(dir - 2.0f * glm::dot(dir, normal) * normal);
    const glm::vec3 reflOrigin = hitPos + normal * 1.0e-3f;

    VoxelRayState secondary;
    secondary.scene = &scene;
    secondary.cfg = &cfg;
    secondary.rayDir = reflDir;
    secondary.voxelLengthM = vLen;
    secondary.absCosZenith = std::abs(static_cast<double>(reflDir.y));
    secondary.bandCount = nb;
    secondary.gamma.assign(nb, 1.0);
    secondary.tbUp.assign(nb, 0.0);
    secondary.cumNadirVwc.assign(nb, 0.0);

    voxelrt::IndexRay sRay{
        {reflOrigin.x, reflOrigin.y, reflOrigin.z},
        {reflDir.x, reflDir.y, reflDir.z},
        1.0e-3
    };
    voxelrt::visitVoxelSegments(*scene.grid, sRay, &secondary, visitPrimaryOrSecondary);

    bool secOpaque = secondary.hitOpaque;
    SurfaceKind secKind = SurfaceKind::Other;
    glm::vec3 secNormal{0.0f, 1.0f, 0.0f};
    double secIncDeg = 0.0, secTs = 295.0, secSm = 0.25;
    if (secOpaque) {
        const auto& sVox = (*scene.voxels)[secondary.opaqueCell];
        const auto& sMesh = (*scene.meshes)[static_cast<std::size_t>(secondary.opaqueMeshId)];
        secKind = classifyVoxel(scene, secondary.opaqueMeshId);
        secNormal = resolveNormal(sVox, secondary.opaqueHit, reflDir);
        const double c2 = std::clamp(static_cast<double>(glm::dot(secNormal, -reflDir)), 0.0, 1.0);
        secIncDeg = std::acos(c2) * (180.0 / stream::kPi);
        secTs = voxelTemperatureK(scene, secondary.opaqueCell, sMesh);
        secSm = secKind == SurfaceKind::Soil ? voxelSoilMoisture(scene, secondary.opaqueCell, sMesh) : 0.25;
    }

    const std::array<double, 3> viewArr{viewToSensor.x, viewToSensor.y, viewToSensor.z};
    const std::array<double, 3> normArr{normal.x, normal.y, normal.z};

    for (std::size_t b = 0; b < nb; ++b) {
        const auto& band = cfg.bands[b];
        const auto surf = evaluateOpaqueSurface(surfKind, band, cfg, localIncDeg, ts, sm);
        if (!surf.ok) continue;

        double tbDownH = secondary.tbUp[b] + secondary.gamma[b] * skyBrightnessAlong(atm, b, cfg.skyBrightnessK, reflDir.y);
        double tbDownV = tbDownH;
        if (secOpaque) {
            const auto surf2 = evaluateOpaqueSurface(secKind, band, cfg, secIncDeg, secTs, secSm);
            if (surf2.ok) {
                const glm::vec3 refl2 = glm::normalize(reflDir - 2.0f * glm::dot(reflDir, secNormal) * secNormal);
                const double sky2 = skyBrightnessAlong(atm, b, cfg.skyBrightnessK, refl2.y);
                const double e2h = surf2.eh * secTs + surf2.rh * sky2;
                const double e2v = surf2.ev * secTs + surf2.rv * sky2;
                const std::array<double, 3> v2{-reflDir.x, -reflDir.y, -reflDir.z};
                const std::array<double, 3> n2{secNormal.x, secNormal.y, secNormal.z};
                const auto rot2 = stream::microwaveRotatePolarization(e2h, e2v, v2, n2, normArr);
                tbDownH = secondary.tbUp[b] + secondary.gamma[b] * rot2[0];
                tbDownV = secondary.tbUp[b] + secondary.gamma[b] * rot2[1];
            }
        }

        const double tbSurfLocH = surf.eh * ts + surf.rh * tbDownH;
        const double tbSurfLocV = surf.ev * ts + surf.rv * tbDownV;
        const auto tbSurfGlob = stream::microwaveRotatePolarization(tbSurfLocH, tbSurfLocV, viewArr, normArr);

        outTb[2 * b] = primary.tbUp[b] + primary.gamma[b] * tbSurfGlob[0];
        outTb[2 * b + 1] = primary.tbUp[b] + primary.gamma[b] * tbSurfGlob[1];
    }
    return true;
}

// 按相机视角生成被动微波多波段图像并写出产品。
bool renderAndWriteVoxelMicrowave(const VoxelSceneView& scene,
                                  const Config& cfg,
                                  const VoxelViewRequest& req,
                                  FileIO& io)
{
    if (!cfg.enabled || cfg.bands.empty()) return true;
    if (req.width <= 0 || req.height <= 0 || !scene.grid) return false;

    const int width = req.width, height = req.height;
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t outBands = cfg.bands.size() * 2U;
    const int samples = std::clamp(cfg.samples, 1, 64);
    const int threads = req.threads > 0 ? req.threads : std::max(1, omp_get_max_threads());

    const glm::vec3 half((scene.voxelSizeXzy.x + 1) / 2, 0, (scene.voxelSizeXzy.z + 1) / 2);
    const glm::vec3 origin = glm::vec3(req.sensor.viewInverse * glm::vec4(0, 0, 0, 1)) + half;

    std::vector<double> freqs;
    for (const auto& b : cfg.bands) freqs.push_back(b.frequencyGHz);
    const auto atm = stream::buildMicrowaveAtmosphere(cfg.atmosphere, freqs);

    std::vector<float> source(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
    cpu::parallelRanges(pixels, 64, threads, [&](std::size_t begin, std::size_t end) {
        std::vector<double> rayTb(outBands);
        std::vector<double> sumTb(outBands);
        for (std::size_t pixel = begin; pixel < end; ++pixel) {
            const int u = static_cast<int>(pixel % static_cast<std::size_t>(width));
            const int v = static_cast<int>(pixel / static_cast<std::size_t>(width));
            std::fill(sumTb.begin(), sumTb.end(), 0.0);
            int hits = 0;
            raytracing::PixelSampler sampler(static_cast<std::uint32_t>(pixel), 0x51a7u, false);
            for (int s = 0; s < samples; ++s) {
                sampler.sample(s);
                const auto jitter = sampler.primary();
                const float x = (static_cast<float>(u) + jitter[0]) / static_cast<float>(width) * 2.0f - 1.0f;
                const float y = (static_cast<float>(v) + jitter[1]) / static_cast<float>(height) * 2.0f - 1.0f;
                const auto target = req.sensor.projInverse * glm::vec4(x, y, 1.0f, 1.0f);
                const auto dir = glm::normalize(glm::vec3(req.sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0.0f)));
                if (!traceVoxelMicrowaveRay(scene, cfg, origin, dir, rayTb, &atm)) continue;
                bool allFinite = true;
                for (std::size_t k = 0; k < outBands; ++k) if (!std::isfinite(rayTb[k])) { allFinite = false; break; }
                if (!allFinite) continue;
                if (!atm.empty()) {
                    // 大气顶：T_up + Γ·T_B,toc（地表出射已含朝上方向的大气下行反射）。
                    const double vz = viewZenithFromRay(dir.y);
                    for (std::size_t b = 0; b < cfg.bands.size(); ++b) {
                        const auto a = atm[b].at(vz);
                        rayTb[2 * b] = a.upwellingK + a.transmittance * rayTb[2 * b];
                        rayTb[2 * b + 1] = a.upwellingK + a.transmittance * rayTb[2 * b + 1];
                    }
                }
                for (std::size_t k = 0; k < outBands; ++k) sumTb[k] += rayTb[k];
                ++hits;
            }
            if (hits > 0) {
                const double inv = 1.0 / static_cast<double>(hits);
                for (std::size_t k = 0; k < outBands; ++k)
                    source[k * pixels + pixel] = static_cast<float>(sumTb[k] * inv);
            }
        }
    });

    const float* toWrite = source.data();
    std::vector<float> orth;
    if (!req.perspective && req.orthCx.size() >= 4 && req.orthCy.size() >= 4) {
        orth.assign(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                const int ii = static_cast<int>(i * req.orthCx[0] + j * req.orthCx[1] + i * j * req.orthCx[2] + req.orthCx[3]);
                const int jj = static_cast<int>(i * req.orthCy[0] + j * req.orthCy[1] + i * j * req.orthCy[2] + req.orthCy[3]);
                if (ii < 0 || ii >= width || jj < 0 || jj >= height) continue;
                const std::size_t dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(width) + static_cast<std::size_t>(i);
                const std::size_t src = static_cast<std::size_t>(jj) * static_cast<std::size_t>(width) + static_cast<std::size_t>(ii);
                for (std::size_t k = 0; k < outBands; ++k)
                    orth[k * pixels + dst] = source[k * pixels + src];
            }
        }
        toWrite = orth.data();
    }

    return io.writeTIFData(req.outputDir, toWrite, width, height, static_cast<int>(outBands),
                           req.angle, req.time, atm.empty() ? "_v_mw" : "_v_mw_a", req.kpos, false, bandNames(cfg.bands));
}

namespace {

struct VoxelRadarState {
    const VoxelSceneView* scene{nullptr};
    const RadarConfig* cfg{nullptr};
    glm::vec3 rayDir{0, -1, 0};
    double voxelLengthM{1.0};
    double absCosZenith{1.0};
    std::size_t bandCount{0};
    bool accumulateVolume{true};
    std::vector<double> tau2;       // 累计双向透过率 exp(-2 τ)
    std::vector<double> vegCo;      // 植被同极化（VV/HH）体散射累积
    std::vector<double> vegCross;   // 植被交叉极化（VH）体散射累积
    std::vector<double> cumNadirVwc;
    bool touchedAny{false};
    bool hitOpaque{false};
    voxelrt::OccupiedVoxelHit opaqueHit{};
    std::size_t opaqueCell{0};
    int opaqueMeshId{-1};
};

// 在雷达射线的占据区间累计植被衰减与散射贡献。
bool visitRadarRay(void* ctx, const voxelrt::OccupiedVoxelHit& hit, double exitTime)
{
    auto& s = *static_cast<VoxelRadarState*>(ctx);
    // 与被动微波 visitPrimaryOrSecondary 同一套体元解析：面元单元、网格→实例→网格体、烟雾/雾跳过。
    const auto cell = resolveSurfaceCell(*s.scene->voxels, hit);
    if (cell >= s.scene->voxels->size()) return true;
    const int meshId = meshIdForVoxel(*s.scene, cell);
    if (meshId < 0) return true;
    const auto& mesh = (*s.scene->meshes)[static_cast<std::size_t>(meshId)];
    if (isParticipatingSmokeOrFog(*s.scene, mesh)) return true;
    const SurfaceKind kind = classifyVoxel(*s.scene, meshId);
    s.touchedAny = true;

    if (kind == SurfaceKind::Vegetation) {
        const double pathM = std::max(0.0, (exitTime - hit.time) * s.voxelLengthM);
        if (!(pathM > 0.0)) return true;
        const double lad = voxelLad(*s.scene, cell, mesh);
        if (!(lad > 0.0)) return true;
        const double cosZ = std::max(s.absCosZenith, 0.05);  // 与被动微波 muEff 同一下限
        for (std::size_t b = 0; b < s.bandCount; ++b) {
            const auto& band = s.cfg->bands[b];
            const double dVwcNadirRaw = lad * pathM * cosZ * band.vwcPerLai;
            const double remain = std::max(0.0, band.maxVwc - s.cumNadirVwc[b]);
            const double dVwcNadir = std::min(dVwcNadirRaw, remain);
            if (!(dVwcNadir > 0.0)) continue;
            s.cumNadirVwc[b] += dVwcNadir;
            const double dTau = band.wcmB * (dVwcNadir / cosZ);
            const double segTau2 = std::exp(-2.0 * dTau);
            if (s.accumulateVolume) {
                const double weight = s.tau2[b] * cosZ * (1.0 - segTau2);
                s.vegCo[b] += weight * band.wcmACo;
                s.vegCross[b] += weight * band.wcmACross;
            }
            s.tau2[b] *= segTau2;
        }
        return true;
    }

    s.hitOpaque = true;
    s.opaqueHit = hit;
    s.opaqueCell = cell;
    s.opaqueMeshId = meshId;
    return false;
}

}  // namespace

// 按表面类型和极化计算单条观测射线的雷达后向散射。
bool traceVoxelRadarRay(const VoxelSceneView& scene,
                        const RadarConfig& cfg,
                        const glm::vec3& originIndex,
                        const glm::vec3& direction,
                        std::vector<double>& outLinear)
{
    const std::size_t nb = cfg.bands.size();
    outLinear.assign(nb * 3U, std::numeric_limits<double>::quiet_NaN());
    if (!scene.grid || !scene.voxels || !scene.meshes || !scene.instances || nb == 0) return false;

    const glm::vec3 dir = glm::normalize(direction);
    const double vLen = std::max(1.0e-4, static_cast<double>(scene.voxelLengthM));

    VoxelRadarState primary;
    primary.scene = &scene;
    primary.cfg = &cfg;
    primary.rayDir = dir;
    primary.voxelLengthM = vLen;
    primary.absCosZenith = std::abs(static_cast<double>(dir.y));
    primary.bandCount = nb;
    primary.accumulateVolume = true;
    primary.tau2.assign(nb, 1.0);
    primary.vegCo.assign(nb, 0.0);
    primary.vegCross.assign(nb, 0.0);
    primary.cumNadirVwc.assign(nb, 0.0);

    voxelrt::IndexRay pRay{
        {originIndex.x, originIndex.y, originIndex.z},
        {dir.x, dir.y, dir.z},
        0.0
    };
    voxelrt::visitVoxelSegments(*scene.grid, pRay, &primary, visitRadarRay);
    if (!primary.touchedAny) return false;

    if (!primary.hitOpaque) {
        for (std::size_t b = 0; b < nb; ++b) {
            outLinear[3 * b] = primary.vegCo[b];
            outLinear[3 * b + 1] = primary.vegCross[b];
            outLinear[3 * b + 2] = primary.vegCo[b];
        }
        return true;
    }

    const auto& hitVoxel = (*scene.voxels)[primary.opaqueCell];
    const auto& hitMesh = (*scene.meshes)[static_cast<std::size_t>(primary.opaqueMeshId)];
    const SurfaceKind surfKind = classifyVoxel(scene, primary.opaqueMeshId);
    const glm::vec3 normal = resolveNormal(hitVoxel, primary.opaqueHit, dir);
    const glm::vec3 viewToRadar = -dir;
    const double cosLoc = std::clamp(static_cast<double>(glm::dot(normal, viewToRadar)), 0.0, 1.0);
    const double localIncDeg = std::acos(cosLoc) * (180.0 / stream::kPi);
    const double ts = voxelTemperatureK(scene, primary.opaqueCell, hitMesh);
    const double sm = surfKind == SurfaceKind::Soil ? voxelSoilMoisture(scene, primary.opaqueCell, hitMesh) : 0.25;

    // 二次镜面反射射线：追踪树干/墙面/船体与地面/水面构成的二面角强回波（Double-Bounce）。
    const glm::vec3 hitPos = originIndex + static_cast<float>(primary.opaqueHit.time) * dir;
    const glm::vec3 reflDir = glm::normalize(dir - 2.0f * glm::dot(dir, normal) * normal);
    const glm::vec3 reflOrigin = hitPos + normal * 1.0e-3f;

    VoxelRadarState secondary;
    secondary.scene = &scene;
    secondary.cfg = &cfg;
    secondary.rayDir = reflDir;
    secondary.voxelLengthM = vLen;
    secondary.absCosZenith = std::abs(static_cast<double>(reflDir.y));
    secondary.bandCount = nb;
    secondary.accumulateVolume = false;
    secondary.tau2.assign(nb, 1.0);
    secondary.cumNadirVwc.assign(nb, 0.0);

    voxelrt::IndexRay sRay{
        {reflOrigin.x, reflOrigin.y, reflOrigin.z},
        {reflDir.x, reflDir.y, reflDir.z},
        1.0e-3
    };
    voxelrt::visitVoxelSegments(*scene.grid, sRay, &secondary, visitRadarRay);

    bool hasDihedral = false;
    SurfaceKind secKind = SurfaceKind::Other;
    double secIncDeg = 0.0, secTs = 295.0, secSm = 0.25, dihedralWeight = 0.0;
    if (secondary.hitOpaque && cfg.dihedralGain > 0.0) {
        const auto& sVox = (*scene.voxels)[secondary.opaqueCell];
        const auto& sMesh = (*scene.meshes)[static_cast<std::size_t>(secondary.opaqueMeshId)];
        secKind = classifyVoxel(scene, secondary.opaqueMeshId);
        const glm::vec3 secNormal = resolveNormal(sVox, secondary.opaqueHit, reflDir);
        const double c2 = std::clamp(static_cast<double>(glm::dot(secNormal, -reflDir)), 0.0, 1.0);
        secIncDeg = std::acos(c2) * (180.0 / stream::kPi);
        const glm::vec3 refl2 = glm::normalize(reflDir - 2.0f * glm::dot(reflDir, secNormal) * secNormal);
        const double muRetro = static_cast<double>(glm::dot(refl2, viewToRadar));
        dihedralWeight = radarDihedralWeight(muRetro, cfg);
        if (dihedralWeight > 0.0) {
            hasDihedral = true;
            secTs = voxelTemperatureK(scene, secondary.opaqueCell, sMesh);
            secSm = secKind == SurfaceKind::Soil ? voxelSoilMoisture(scene, secondary.opaqueCell, sMesh) : 0.25;
        }
    }

    const std::array<double, 3> viewArr{viewToRadar.x, viewToRadar.y, viewToRadar.z};
    const std::array<double, 3> normArr{normal.x, normal.y, normal.z};

    for (std::size_t b = 0; b < nb; ++b) {
        const auto& band = cfg.bands[b];
        const auto surf = evaluateOpaqueRadarSurface(surfKind, band, cfg, localIncDeg, ts, sm);
        if (!surf.ok) continue;

        double locVv = surf.vv, locVh = surf.vh, locHh = surf.hh;
        if (hasDihedral) {
            const auto r1 = evaluateOpaqueRadarReflectivity(surfKind, band, cfg, localIncDeg, ts, sm);
            const auto r2 = evaluateOpaqueRadarReflectivity(secKind, band, cfg, secIncDeg, secTs, secSm);
            const double w = secondary.tau2[b] * dihedralWeight;
            const double dbHh = w * r1[0] * r2[0];
            const double dbVv = w * r1[1] * r2[1];
            const double dbVh = stream::kRadarDihedralCrossRatio * 0.5 * (dbHh + dbVv);
            locHh += dbHh;
            locVv += dbVv;
            locVh += dbVh;
        }

        const auto glob = stream::radarRotateBackscatter(locVv, locVh, locHh, viewArr, normArr);
        outLinear[3 * b] = primary.vegCo[b] + primary.tau2[b] * glob[0];
        outLinear[3 * b + 1] = primary.vegCross[b] + primary.tau2[b] * glob[1];
        outLinear[3 * b + 2] = primary.vegCo[b] + primary.tau2[b] * glob[2];
    }
    return true;
}

// 将各像素雷达射线结果汇集为多极化图像并写出。
bool renderAndWriteVoxelRadar(const VoxelSceneView& scene,
                              const RadarConfig& cfg,
                              const VoxelViewRequest& req,
                              FileIO& io)
{
    if (!cfg.enabled || cfg.bands.empty()) return true;
    if (req.width <= 0 || req.height <= 0 || !scene.grid) return false;

    const int width = req.width, height = req.height;
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t outBands = cfg.bands.size() * 3U;
    const int samples = std::clamp(cfg.samples, 1, 64);
    const int threads = req.threads > 0 ? req.threads : std::max(1, omp_get_max_threads());

    const glm::vec3 half((scene.voxelSizeXzy.x + 1) / 2, 0, (scene.voxelSizeXzy.z + 1) / 2);
    const glm::vec3 origin = glm::vec3(req.sensor.viewInverse * glm::vec4(0, 0, 0, 1)) + half;

    std::vector<double> freqs;
    for (const auto& b : cfg.bands) freqs.push_back(b.frequencyGHz);
    const auto atm = stream::buildMicrowaveAtmosphere(cfg.atmosphere, freqs);

    std::vector<float> sourceLinear(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
    cpu::parallelRanges(pixels, 64, threads, [&](std::size_t begin, std::size_t end) {
        std::vector<double> rayLin(outBands);
        std::vector<double> sumLin(outBands);
        for (std::size_t pixel = begin; pixel < end; ++pixel) {
            const int u = static_cast<int>(pixel % static_cast<std::size_t>(width));
            const int v = static_cast<int>(pixel / static_cast<std::size_t>(width));
            std::fill(sumLin.begin(), sumLin.end(), 0.0);
            int hits = 0;
            raytracing::PixelSampler sampler(static_cast<std::uint32_t>(pixel), 0x73a9u, false);
            for (int s = 0; s < samples; ++s) {
                sampler.sample(s);
                const auto jitter = sampler.primary();
                const float x = (static_cast<float>(u) + jitter[0]) / static_cast<float>(width) * 2.0f - 1.0f;
                const float y = (static_cast<float>(v) + jitter[1]) / static_cast<float>(height) * 2.0f - 1.0f;
                const auto target = req.sensor.projInverse * glm::vec4(x, y, 1.0f, 1.0f);
                const auto dir = glm::normalize(glm::vec3(req.sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0.0f)));
                if (!traceVoxelRadarRay(scene, cfg, origin, dir, rayLin)) continue;
                bool allFinite = true;
                for (std::size_t k = 0; k < outBands; ++k) if (!std::isfinite(rayLin[k])) { allFinite = false; break; }
                if (!allFinite) continue;
                if (!atm.empty()) {
                    const double vz = viewZenithFromRay(dir.y);
                    for (std::size_t b = 0; b < cfg.bands.size(); ++b) {
                        const double t = atm[b].at(vz).transmittance;
                        for (std::size_t p = 0; p < 3; ++p) rayLin[3 * b + p] *= t * t;  // 双程衰减
                    }
                }
                for (std::size_t k = 0; k < outBands; ++k) sumLin[k] += rayLin[k];
                ++hits;
            }
            if (hits > 0) {
                const double inv = 1.0 / static_cast<double>(hits);
                for (std::size_t k = 0; k < outBands; ++k)
                    sourceLinear[k * pixels + pixel] = static_cast<float>(sumLin[k] * inv);
            }
        }
    });

    std::vector<float> outDb(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
    const bool doOrth = !req.perspective && req.orthCx.size() >= 4 && req.orthCy.size() >= 4;
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            const std::size_t dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(width) + static_cast<std::size_t>(i);
            std::size_t src = dst;
            if (doOrth) {
                const int ii = static_cast<int>(i * req.orthCx[0] + j * req.orthCx[1] + i * j * req.orthCx[2] + req.orthCx[3]);
                const int jj = static_cast<int>(i * req.orthCy[0] + j * req.orthCy[1] + i * j * req.orthCy[2] + req.orthCy[3]);
                if (ii < 0 || ii >= width || jj < 0 || jj >= height) continue;
                src = static_cast<std::size_t>(jj) * static_cast<std::size_t>(width) + static_cast<std::size_t>(ii);
            }
            for (std::size_t k = 0; k < outBands; ++k) {
                const float val = sourceLinear[k * pixels + src];
                if (!std::isfinite(val)) continue;
                double lin = static_cast<double>(val);
                if (cfg.looks > 0) {
                    const std::uint64_t seed = (static_cast<std::uint64_t>(dst) << 16U) ^
                                               (static_cast<std::uint64_t>(k) * 0x9e3779b97f4a7c15ULL);
                    lin *= stream::radarSpeckleFactor(cfg.looks, seed);
                }
                outDb[k * pixels + dst] = static_cast<float>(stream::radarLinearToDb(lin));
            }
        }
    }

    return io.writeTIFData(req.outputDir, outDb.data(), width, height, static_cast<int>(outBands),
                           req.angle, req.time, atm.empty() ? "_v_sar" : "_v_sar_a", req.kpos, false, radarBandNames(cfg.bands));
}

}  // namespace histream::mw3d
