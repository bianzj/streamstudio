// VoxelEB CPU 冠层能量平衡：逐体元更新气动阻抗、叶片生理和土壤热状态，按场景归并稳定度反馈。

#pragma once

#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "voxelebio.h"
#include "../shared/geometry/surface_raster.h"  // 2026-12-15：resolvedLeafDensity
#include "cpu_leaf_bio.h"
#include "cpu_soil_energy.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/physics/energyphysics.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/shader/physical_budget.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace histream::voxeleb {

// Indexed exactly like voxellinks. Radiation replaces only the incident fields
// each node. Temperatures and the committed soil history survive across nodes.
struct CanopyState {
    float solar = 0, direct = 0, diffuse = 0, directPar = 0, diffusePar = 0;
    float longwave = 0, sunlitK = 0, shadedK = 0, skyDiffuse = 0;
    float grossSun = 0, grossShade = 0, netSun = 0, netShade = 0, residual = 0;
    float raa = 0, rssSun = 0, rssShade = 0, ciSun = 0, ciShade = 0;
    SoilFluxes sunlit{}, shaded{}; // H and LE per face; Rn and residual per whole leaf
    float wetSun = 0, wetShade = 0; // 2026-12-15：LE 中湿叶蒸发部分（每单面 W m-2，wetCanopy = deardorff）
    std::shared_ptr<const SoilState> soilState; // no soil column allocated for foliage
    bool retainedPreviousState = false;
    // 2026-12-16：control.voxelSensitivity 的 vcmax 组（只在敏感度工作副本里 ≠ 1；与 GPU voxelVcmaxScales 同一规则）。
    float vcmaxScale = 1.0f;
};

namespace canopy_balance {
namespace ue = stream::unified;

struct Ground {
    SoilState candidate{};
    SoilStorageResponse storage;
    facetphysics::SoilResponse column;
};

struct Cell {
    const Canopy* leaf{};
    int bioId{}, groundIndex{-1};
    float height{}, lai{}, width{}, lad{}, emissivity{}, legacyInverseL{};
    float priorSun{}, priorShade{};
};

// 通过体元实例间接查找网格；越界由容器报告。
inline const MeshLink& meshFor(const VoxelebIO& scene, const VoxelLink& v)
{
    return scene.m_meshio->meshLinks.at(scene.m_instanceio->instanceLinks.at(v.instanceId).meshId);
}

// 叶面积密度优先取六面体记录，其次取启用的平面 LAD，再解析体元值和冠层默认值。
inline float density(const VoxelebIO& scene, const VoxelLink& v, const Canopy& canopy)
{
    if (v.hexId >= 0) return std::max(scene.m_voxelio->voxelHexs.at(v.hexId).rho, 0.0f);
    if (scene.setting.islad >= 1)
        return std::max(scene.m_surfio->lads.at(v.voxelId.x + v.voxelId.z * scene.setting.voxelSize.x), 0.0f);
    // 2026-12-15：三维栅格参数的逐体元 LAD（< 0 = 冠层高度范围外，密度 0），与着色器 ResolveTurbidDensity 同一规则。
    return surface_raster::resolvedLeafDensity(v.leafDensity, canopy.density);
}

// aeresist.comp::columnCanopy. Walk the actual sparse column once per node,
// not a scene-average LAI or a projected shadow mask. Accessors are per worker.
template<class Accessor>
inline void groundCanopy(const VoxelebIO& scene, const VoxelLink& v, Cell& cell, Accessor& access)
{
    const auto& links = scene.m_voxelio->voxellinks;
    const auto pos = v.voxelId;
    float lai = 0, top = 0, width = 0;
    const int levels = std::max(1, scene.setting.voxelSize.y) + 1;
    for (int dy = 1; dy <= levels && dy < 2048; ++dy) {
        const int id = access.getValue(nanovdb::Coord(pos.x, pos.y + dy, pos.z));
        if (id < 0 || std::size_t(id) >= links.size()) continue;
        const auto& mesh = meshFor(scene, links[id]);
        if (mesh.type != int(Type::VEGETATION)) continue;
        const auto& canopy = scene.m_meshio->canopies.at(mesh.canopyId);
        if (canopy.structureType == 2 || canopy.structureType == 3) continue;
        lai += density(scene, links[id], canopy) * scene.setting.scale;
        top = float(dy) * scene.setting.scale;
        width = std::max(width, canopy.leafwidth);
    }
    if (lai > 0.01f) {
        cell.height = top;
        cell.lai = lai;
        cell.width = std::max(width, 0.0001f);
    } else if (scene.aeroconds[v.aeroId].lai <= 0.001f) {
        cell.height = 0;
    }
}

// Only integer reductions cross worker boundaries, with the same fixed-point
// scales as ebState in aeresist.comp and budget.comp.
struct Totals {
    std::int64_t friction{}, height{}, columns{}, sensible{};
    bool failed{};
};

// 分块遍历叶片和地面单元，结束后按块序归并定点统计量与失败标志。
template<class Body>
inline Totals sweep(const std::vector<Cell>& cells, int threads, Body&& body)
{
    constexpr std::size_t grain = 16;
    std::vector<Totals> chunks((cells.size() + grain - 1) / grain);
    cpu::parallelRanges(cells.size(), grain, threads, [&](std::size_t begin, std::size_t end) {
        Totals local;
        for (auto i = begin; i < end; ++i)
            if (cells[i].leaf || cells[i].groundIndex >= 0) body(i, cells[i], local);
        chunks[begin / grain] = local;
    });
    Totals result;
    for (const auto& chunk : chunks) {
        result.friction += chunk.friction;
        result.height += chunk.height;
        result.columns += chunk.columns;
        result.sensible += chunk.sensible;
        result.failed |= chunk.failed;
    }
    return result;
}

struct Exchange {
    double inverseL{}, gust{}, sensible{}, friction{}, height{}, targetChange{};
    double relax{0.5}, previousError{};
    double low{std::numeric_limits<double>::quiet_NaN()}, high{low};
    int expansions{}, inner{};
};

// Raupach geometry and the in-canopy path from aeresist.comp, including the
// extra path to a shorter understory. Use the shared MOST and network laws.
inline float resistance(const Cell& c, const Meteo& w, const Exchange& ex, bool most,
                        ue::CanopyResistanceNetwork network, float rho, float viscosity,
                        float kbOverride, Totals& totals)
{
    constexpr float k = float(ue::kKarman);
    const float invL = most ? float(ex.inverseL) : c.legacyInverseL;
    const float wind = float(ue::effectiveWind(w.u, float(ex.gust)));
    const float bareZ = std::max(w.z, 2.0f);
    float ustar = float(ue::frictionVelocity(wind, bareZ, 0.01f, invL)), effectiveZ = bareZ;
    float ra = 0;
    const float h = c.height, lai = c.lai;
    if (!c.leaf || h <= 0.01f) {
        const float kb = float(ue::heatRoughnessKb(ue::kKbYang2008, 0.01f, ustar, float(ex.sensible),
                                                   rho, viscosity, std::max(kbOverride, 0.0f)));
        ra = std::max(float(ue::bulkResistance(bareZ, 0.01f, kb, wind, invL)), 1.0f);
    }
    if (h > 0.01f) {
        // 由植被高度和面积指数估计零平面位移高度。
        const auto displacement = [](float height, float area) {
            const float sq = std::sqrt(20.6f * area / 2.0f);
            return height * (1.0f - (1.0f - std::exp(-sq)) / sq);
        };
        // 按有效深度及面积指数求空气动力粗糙度长度。
        const auto roughness = [k](float depth, float area) {
            const float g = std::max(3.3f, std::pow(0.01f + 0.35f * area / 2.0f, -0.5f));
            return depth * std::exp(-k * g + 0.2f);
        };
        const float z = std::max(w.z, h + std::max(2.0f, 0.5f * h)), zr = 2.5f * h;
        const float d = displacement(h, lai), z0 = roughness(h - d, lai);
        const float u = float(ue::frictionVelocity(wind, z - d, z0, invL));
        const float rai = z > zr ? (std::log((z - d) / (zr - d)) - float(ue::psih(ue::zeta(z - d, invL)))
            + float(ue::psih(ue::zeta(zr - d, invL)))) / (k * u) : 0.0f;
        const float rar = float(ue::roughnessSublayerResistance(u, zr, h, d, invL));
        const float kh = float(ue::canopyTopKh(u, zr, h, d, invL));
        const float n = 0.2f * lai / (2 * k * k), scale = h * std::sinh(n) / (n * kh);
        // 计算冠层内高度 y 的剖面函数，供不同高度间作差。
        const auto profile = [&](float y) {
            const float a = std::exp(n * y / h);
            return std::log((a - 1.0f) / (a + 1.0f));
        };
        const float y1 = z0 + d, p1 = profile(y1);
        float above = rai + rar + scale * (profile(h) - p1);
        if (!c.leaf) {
            const float rws = scale * (p1 - profile(0.01f));
            const float under = float(ue::canopySoilResistance(network, above, lai, rws, 10.0f));
            const float x = std::clamp(lai / 0.5f, 0.0f, 1.0f), weight = x * x * (3 - 2 * x);
            ra = weight * under + (1 - weight) * ra;
            ustar = weight * u + (1 - weight) * ustar;
            effectiveZ = weight * (z - d) + (1 - weight) * bareZ;
        } else {
            const float uh = std::max(u / k * (std::log((h - d) / z0) - float(ue::psim(ue::zeta(h - d, invL)))
                + float(ue::psim(ue::zeta(z0, invL)))), 0.01f);
            const float uz0 = uh * std::exp(n * (y1 / h - 1));
            float width = c.width;
            if (c.leaf->height < h) {
                const float db = std::max(displacement(c.leaf->height, c.leaf->lai), 0.01f);
                const float zb = std::max(roughness(c.leaf->height - db, c.leaf->lai), 0.01f);
                above += scale * (p1 - profile(db + zb));
                width = c.leaf->leafwidth;
            }
            ra = 2.0f * float(ue::canopyLeafResistancePerLeaf(network, above, lai, width, uz0));
        }
    }
    if (!c.leaf && most && std::isfinite(ustar) && std::isfinite(effectiveZ)) {
        ++totals.columns;
        totals.friction += std::lround(1.0e4f * std::clamp(ustar, 0.0f, 20.0f));
        totals.height += std::lround(100.0f * std::clamp(effectiveZ, 0.0f, 2000.0f));
    }
    return std::isfinite(ra) && ra >= 1.0f ? ra : 50.0f; // shader guard
}

// 分别更新受光和背阴叶片的同化速率、胞间 CO₂ 与气孔阻力。
inline void physiology(const VoxelebIO& scene, const Meteo& w, const Cell& cell, const VoxelLink& v,
                       CanopyState& s, int iteration, float rho, float rootStress)
{
    LeafBioInput env{};
    env.method = scene.vegetationTemperatureMethod;
    env.energyIteration = iteration;
    env.heightM = (float(v.voxelId.y) + 0.5f) * scene.setting.scale;
    env.canopyHeightM = cell.leaf->height;
    env.airTemperatureC = w.Ta;
    env.vaporPressureHpa = w.ea;
    env.co2Ppm = w.Ca;
    env.oxygenMmolMol = w.Oa;
    env.pressureHpa = w.p;
    env.airDensity = rho;
    env.raa = s.raa;
    env.directPar = s.directPar;
    env.diffusePar = s.diffusePar;
    env.diffuseAbsorbed = s.diffuse + s.longwave;
    env.directAbsorbed = s.direct;
    env.emissivity = cell.emissivity;
    env.rootStress = rootStress; // 2026-12-08 参数统一：与 GLSL 在共享叶片核内应用一次根系 β。
    auto bio = scene.m_meshio->leafbios.at(cell.bioId);
    if (s.vcmaxScale > 0.0f && s.vcmaxScale != 1.0f) bio.Vcmax *= s.vcmaxScale;  // 2026-12-16：敏感度（同 GPU）
    env.sunlit = false;
    env.leafTemperatureK = s.shadedK;
    env.previousRcw = s.rssShade;
    const auto shade = solveLeafBio(bio, env);
    s.grossShade = shade.gross;
    s.netShade = shade.net;
    s.ciShade = shade.ciPpm;
    s.rssShade = shade.rcw;
    env.sunlit = true;
    env.leafTemperatureK = s.sunlitK;
    env.previousRcw = s.rssSun;
    const auto sun = solveLeafBio(bio, env);
    s.grossSun = sun.gross;
    s.netSun = sun.net;
    s.ciSun = sun.ciPpm;
    s.rssSun = sun.rcw;
}

// evapo + budget for one conditional surface. Do not weight either branch by
// visibility here: the scene H reduction and the history transfer do that once.
// 2026-12-15：湿叶/干叶（soilWater.wetCanopy = deardorff，Deardorff 1978）：叶片 wetFraction = fwet > 0 时
//   LE = min(fwet·LE(rs = 0), wetLimit·λ) + min((1 − fwet)·LE(rs), massLimit·λ)，湿叶部分只有边界层阻抗；潜热斜率按未受限的
//   部分分别求和。与 GPU evapo.comp / budget.comp 同一公式。wetLatent（可空）返回湿叶部分（每单面 W m-2）。
//   wetFraction <= 0（未启用、无截留水、土壤）时走原路径，逐位不变。
inline SoilFluxes budget(float& temperature, float absorbed, float emissivity, float ra, float rss,
                         const Meteo& w, float rho, const Ground* ground, int method, int side,
                         int iteration, bool finalize, float massLimit,
                         float wetFraction = -1.0f, float wetLimit = -1.0f, float* wetLatent = nullptr)
{
    const float t = temperature, tc = t - 273.15f, faces = ground ? 1.0f : 2.0f;
    const float net = absorbed - faces * leaf_bio::Stefen_Boltzmann(t, emissivity);
    const float ei = leaf_bio::es_fun(tc), eToQ = leaf_bio::MH20 / leaf_bio::MAIR / w.p;
    const float lambda = latentHeatJkg(tc);
    const float rv = std::max(leaf_bio::ue_vapourResistance(ra, faces * rss, w.ea, ei), 1.0f);
    const float dh = rho * leaf_bio::CP / ra;
    const float sensible = dh * (tc - w.Ta);
    const float demand = rho / rv * lambda * (ei * eToQ - w.ea * eToQ);
    const bool limited = massLimit >= 0 && demand > massLimit * lambda;
    float latent = limited ? massLimit * lambda : demand;
    float latentConductance = 0.f;  // 2026-12-15：湿叶/干叶分开时潜热斜率中的 Σ f/r 项
    bool split = false;
    if (wetLatent) *wetLatent = 0.0f;
    if (!ground && wetFraction > 0.0f) {
        split = true;
        const float f = std::min(wetFraction, 1.0f);
        const float rvWet = std::max(leaf_bio::ue_vapourResistance(ra, 0.0f, w.ea, ei), 1.0f);
        const float wetDemand = f * rho / rvWet * lambda * (ei * eToQ - w.ea * eToQ);
        const float dryDemand = (1.0f - f) * demand;
        const bool wetLimited = wetLimit >= 0 && wetDemand > wetLimit * lambda;
        const bool dryLimited = massLimit >= 0 && dryDemand > massLimit * lambda;
        const float wet = wetLimited ? wetLimit * lambda : wetDemand;
        latent = wet + (dryLimited ? massLimit * lambda : dryDemand);
        latentConductance = (wetLimited ? 0.f : f / rvWet) + (dryLimited ? 0.f : (1.0f - f) / rv);
        if (wetLatent) *wetLatent = wet;
    }
    float storage = 0, dg = 0, radiative = 1;
    if (ground) {
        if (method == 0) {
            storage = 0.35f * net;
            radiative = 1.0f - 0.35f;
        } else {
            dg = float(ground->storage.slope);
            storage = method == 2 ? float(ground->column.flux(tc))
                                  : float(ground->storage.slope * (tc + ground->storage.offsetC[side]));
        }
    }
    // H、LE 按单面保存；收支按整叶或单面地表计，储热只属于地表。
    const float residual = streamBudgetResidual(net, faces * sensible, faces * latent, storage, 0.f, 0.f);
    if (!finalize) {
        const float common = rho * lambda * eToQ * std::max(leaf_bio::s_fun(ei, tc), 0.0f);
        // 2026-12-15：无湿叶时保持原表达式（common / rv），逐位不变。
        const float dle = split ? common * latentConductance : (limited ? 0.f : common / rv);
        const float slope = radiative * faces * 4.0f * emissivity * leaf_bio::SIGMASB * std::pow(t, 3.0f)
                          + faces * dh + faces * dle + dg;
        const float damping = ground ? (iteration < 8 ? 0.9f : iteration < 20 ? 0.5f : 0.25f)
                                     : (iteration < 8 ? 0.5f : iteration < 20 ? 0.3f : 0.2f);
        const float next = t + std::clamp(damping * residual / std::max(slope, 1.0f), -5.0f, 5.0f);
        if (std::isfinite(next)) temperature = std::clamp(next, leaf_bio::TMIN_THRESHOLD, leaf_bio::TMAX_THRESHOLD);
    }
    return {net, sensible, latent, storage, residual};
}

// command.cpp::runEB: first 50 relaxed updates, then (only for MOST) freeze
// 1/L while the inner exchange closes and expand/bisect its signed error.
enum class Next { stop, keepResistance, recompute };
// 根据显热反馈更新交换状态，决定复用阻抗、重新计算或停止。
inline Next advance(Exchange& ex, double heat, double rho, double airK, int iteration,
                    bool stable, bool outside)
{
    const bool bracket = iteration >= 50;
    const double factor = bracket ? 2.0 : 1.0;
    const double target = ue::convectiveVelocity(heat, rho, airK);
    const double impliedHeat = ex.gust * ex.gust * ex.gust * rho * ue::kCpAir * airK /
                               (ue::kGravity * ue::kBoundaryLayerHeight);
    const bool exchangeClosed = (std::abs(target - ex.gust) <= 0.05 * factor ||
        (stable && std::abs(std::max(heat, 0.0) - impliedHeat) <= factor)) &&
        std::abs(heat - ex.sensible) <= 5.0 * factor;
    const double relax = bracket ? 0.25 : 0.5;
    ex.gust += relax * (target - ex.gust);
    ex.sensible += relax * (heat - ex.sensible);
    const double z = std::max(ex.height, 0.1), u = std::max(ex.friction, 0.001);
    const double desired = stable ? ue::inverseObukhov(heat, rho, airK, u, z) : ex.inverseL;
    const double error = desired - ex.inverseL;
    ex.targetChange = std::abs(error) * ex.height;
    const bool consistent = (ex.inverseL >= 0 ? heat : -heat) <= 0.25 * factor || std::abs(ex.inverseL * z) <= 0.1;
    const double mismatch = std::abs(heat + rho * ue::kCpAir * airK * u * u * u * ex.inverseL /
                                            (ue::kKarman * ue::kGravity));
    const bool mostClosed = std::abs(error) * z <= (0.02 + 0.02 * std::abs(desired * z)) * factor ||
                            (consistent && mismatch <= factor);
    if (iteration >= 2 && !outside && mostClosed && exchangeClosed) return Next::stop;
    if (bracket) {
        ++ex.inner;
        if (!mostClosed && ((!outside && exchangeClosed) || ex.inner >= 40)) {
            (error > 0 ? ex.low : ex.high) = ex.inverseL;
            double next;
            if (std::isfinite(ex.low) && std::isfinite(ex.high)) next = 0.5 * (ex.low + ex.high);
            else {
                const double step = std::max(std::abs(error), 0.05 / z) * (1 << std::min(ex.expansions++, 6));
                next = std::clamp(ex.inverseL + (error > 0 ? step : -step), -5.0 / z, 1.0 / z);
            }
            if (next == ex.inverseL) return Next::stop;
            ex.inverseL = next;
            ex.inner = 0;
            return Next::recompute;
        }
    } else if (!mostClosed) {
        ex.relax = ex.previousError * error < 0 ? std::max(0.02, 0.5 * ex.relax) : std::min(0.5, 1.1 * ex.relax);
        ex.previousError = error;
        ex.inverseL += ex.relax * error;
        return Next::recompute;
    }
    return exchangeClosed ? Next::keepResistance : Next::recompute;
}
} // namespace canopy_balance

// 2026-12-15：perVoxel（可空，按 voxellinks 下标）为逐体元材质：土壤体元取本柱含水量的 rss / 热性质与蒸发上限，
//   叶片体元取本柱根系胁迫与蒸腾上限（voxel_water_field.h）。为空时全部体元用 soil（未启用水量平衡，逐位不变）。
template<class Shortwave, class Longwave>
bool solveCanopyEnergy(VoxelebIO& scene, const Meteo& weather, const SoilMaterial& soil,
                       std::vector<CanopyState>& states, int threads, Shortwave&& updateShortwave, Longwave&& updateLongwave,
                       const std::vector<SoilMaterial>* perVoxel = nullptr, int fixedIterations = 0)
{
    using namespace canopy_balance;
    const auto& links = scene.m_voxelio->voxellinks;
    const auto* grid = scene.m_voxelio->nanoHandle.grid<int32_t>();
    if (!grid || links.empty() || states.size() != links.size() || !(scene.setting.scale > 0) ||
        !(weather.p > 0 && weather.dTime > 0) || !std::isfinite(weather.p + weather.dTime) ||
        soil.method < 0 || soil.method > 2 || (perVoxel && perVoxel->size() != links.size()))
        throw std::invalid_argument("VoxelEB CPU canopy: invalid grid, pressure, time step or soil method");
    // 优先取逐体元土壤材质，未提供时共用场景材质。
    const auto materialOf = [&](std::size_t i) -> const SoilMaterial& { return perVoxel ? (*perVoxel)[i] : soil; };
    const double airK = double(weather.Ta) + 273.15;
    const double airDensity = 100.0 * weather.p * (1.0 - 0.378 * std::max(double(weather.ea), 0.0) / weather.p) /
                              (287.05 * airK);
    const float rho = 100.0f * weather.p * (1.0f - 0.378f * std::max(weather.ea, 0.0f) / weather.p) /
                      (287.05f * (weather.Ta + 273.15f));
    const float viscosity = float(ue::airKinematicViscosity(weather.Ta + 273.15f, std::max(weather.p, 1.0f) * 100));
    const auto network = static_cast<ue::CanopyResistanceNetwork>(scene.canopyResistanceNetwork);
    const auto size = scene.setting.voxelSize;
    const double footprint = std::max(1.0, double(size.x) * size.z);
    std::vector<Cell> cells(links.size());
    int groundCount = 0;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const auto& v = links[i];
        if (!v.isValid) continue;
        const auto& mesh = meshFor(scene, v);
        if (mesh.type == int(Type::NO)) continue;
        const auto& aero = scene.aeroconds.at(v.aeroId);
        if (aero.type == 1 || (mesh.type != int(Type::VEGETATION) && mesh.type != int(Type::SOIL)))
            throw std::invalid_argument("VoxelEB CPU canopy supports only vegetation and non-urban flat soil");
        const auto& canopy = scene.m_meshio->canopies.at(mesh.canopyId);
        auto& c = cells[i];
        auto& s = states[i];
        c.height = aero.hc_veg > 0.001f ? aero.hc_veg : std::max(canopy.height, 0.05f);
        c.lai = aero.lai > 0.001f ? aero.lai : std::max(canopy.lai, 0.001f);
        c.width = aero.leafwidth > 0.0001f ? aero.leafwidth : std::max(canopy.leafwidth, 0.0001f);
        c.legacyInverseL = aero.L != 0 && std::abs(aero.L) < 500 ? 1.0f / aero.L : 0.0f;
        if (mesh.type == int(Type::VEGETATION)) {
            if (canopy.structureType == 2 || canopy.structureType == 3)
                throw std::invalid_argument("VoxelEB CPU canopy does not solve participating media");
            c.leaf = &canopy;
            c.bioId = mesh.bioId;
            c.lad = density(scene, v, canopy);
            const auto& thermal = scene.m_meshio->fixedSpectrals.at(std::size_t(mesh.spectralId) * 2002 + 2001);
            c.emissivity = std::clamp(1.0f - thermal.reflectance - thermal.transmittance, 0.0f, 1.0f);
        } else {
            c.groundIndex = groundCount++;
            c.emissivity = materialOf(i).longwaveEmissivity;
            s.rssSun = s.rssShade = materialOf(i).vaporResistance;
            if (!s.soilState) {
                const auto& soil = materialOf(i);
                const auto& profile = scene.initialSoilProfileC;
                s.soilState = std::make_shared<SoilState>(initialSoilState(s.sunlitK, soil.deepTemperatureC,
                    soil.method == 2 && profile ? &*profile : nullptr));
            }
        }
        c.priorSun = s.sunlitK;
        c.priorShade = s.shadedK;
        s.retainedPreviousState = false;
    }
    std::vector<Ground> grounds(groundCount);
    const auto prepareGrounds = [&] {
        cpu::parallelRanges(links.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
            auto access = grid->getAccessor();
            for (auto i = begin; i < end; ++i) {
                auto& c = cells[i];
                if (c.groundIndex < 0) continue;
                groundCanopy(scene, links[i], c, access);
                auto& g = grounds[c.groundIndex];
                g.candidate = *states[i].soilState;
                g.storage = prepareSoilStorage(g.candidate, materialOf(i), states[i].solar, weather.dTime, g.column);
            }
        });
    };

    Exchange ex;
    const bool most = scene.stabilityCorrection && groundCount > 0;
    scene.stabilityAeroUpdates = 0;
    scene.stabilityChange = 0;
    scene.energyFinalized = scene.energyStateCommitted = false;
    // 并行刷新体元阻抗，并从地面列统计量恢复场景摩擦速度和高度。
    const auto aerodynamics = [&]() {
        ++scene.stabilityAeroUpdates;
        const auto sums = sweep(cells, threads, [&](std::size_t i, const Cell& c, Totals& local) {
            states[i].raa = resistance(c, weather, ex, most, network, rho, viscosity, scene.heatRoughnessKb, local);
        });
        if (sums.columns) {
            ex.friction = 1.0e-4 * double(sums.friction) / double(sums.columns);
            ex.height = 0.01 * double(sums.height) / double(sums.columns);
        }
    };
    // 先按同一轮温度更新全场长波，再并行做能量收支并标记无效解。
    const auto energy = [&](int iteration, bool finalize) {
        updateLongwave(); // global barrier: every ray sees the same temperature iterate
        return sweep(cells, threads, [&](std::size_t i, const Cell& c, Totals& local) {
            auto& s = states[i];
            Ground* ground = c.leaf ? nullptr : &grounds[c.groundIndex];
            const auto& material = materialOf(i);
            if (c.leaf && iteration < 25) physiology(scene, weather, c, links[i], s, iteration, rho, material.rootStress);
            const float massLimit = c.leaf ? material.transpirationLimit : material.evaporationLimit;
            const float diffuse = s.diffuse + s.longwave;
            s.sunlit = budget(s.sunlitK, diffuse + s.direct, c.emissivity, s.raa, s.rssSun, weather, rho,
                              ground, material.method, 0, iteration, finalize, massLimit,
                              c.leaf ? material.wetFraction : -1.0f, material.wetLimit, &s.wetSun);
            s.shaded = budget(s.shadedK, diffuse, c.emissivity, s.raa, s.rssShade, weather, rho,
                              ground, material.method, 1, iteration, finalize, massLimit,
                              c.leaf ? material.wetFraction : -1.0f, material.wetLimit, &s.wetShade);
            const bool finite = std::isfinite(s.sunlit.residual) && std::isfinite(s.shaded.residual);
            s.residual = finite ? std::max(std::abs(s.sunlit.residual), std::abs(s.shaded.residual))
                                : std::numeric_limits<float>::infinity();
            local.failed |= s.residual > 2.0f;
            if (!finalize) {
                const float f = std::clamp(s.solar, 0.0f, 1.0f);
                float heat = (1 - f) * s.shaded.sensible + f * s.sunlit.sensible;
                if (c.leaf) heat *= 2.0f * c.lad * scene.setting.scale;
                if (std::isfinite(heat)) local.sensible += std::lround(10.0f * std::clamp(heat, -20000.0f, 20000.0f));
            }
        });
    };
    int iterations = 0;
    bool failed = false;
    const auto solve = [&] {
        prepareGrounds(); // 储热历史分配需要当前短波的受光比例。
        aerodynamics();
        const bool fixed = fixedIterations > 0;
        if (fixed) {
            // 敏感性热启动：固定场景交换参数，不提前退出，只更新工作副本。
            ex.inverseL = scene.inverseObukhov;
            ex.gust = scene.sceneConvectiveVelocity;
            ex.sensible = scene.sceneSensibleHeat;
            aerodynamics();
        }
        physical_flow::couple(fixed ? fixedIterations : (most ? 450 : 50), [&](int i) {
            const auto sums = energy(i, false);
            iterations = i + 1;
            if (fixed) return false;
            scene.stabilitySensibleHeat = 0.1 * double(sums.sensible) / footprint;
            const auto next = advance(ex, scene.stabilitySensibleHeat, airDensity, airK, i, most, sums.failed);
            scene.stabilityChange = ex.targetChange;
            if (next == Next::recompute) aerodynamics();
            return next == Next::stop;
        }, [&] { failed = energy(iterations, true).failed; });
    };
    const auto commit = [&] {
        const auto committed = sweep(cells, threads, [&](std::size_t i, const Cell& c, Totals& local) {
            auto& s = states[i];
            Ground* ground = c.leaf ? nullptr : &grounds[c.groundIndex];
            const bool finite = std::isfinite(s.sunlit.residual) && std::isfinite(s.shaded.residual);
            // updateTp: advance even a finite out-of-tolerance solution, but
            // never advance the history of a rejected non-finite candidate.
            const bool validSolar = s.solar >= 0 && s.solar <= 1;
            bool valid = finite && validSolar && s.sunlitK >= 175 && s.sunlitK <= 380 && s.shadedK >= 175 && s.shadedK <= 380;
            if (valid && ground) {
                auto& next = ground->candidate;
                next.sunlitK = s.sunlitK;
                next.shadedK = s.shadedK;
                valid = commitSoilStorage(next, materialOf(i), s.solar, weather.dTime, ground->column);
                if (valid) s.soilState = std::make_shared<SoilState>(next);
            }
            if (!valid) {
                s.sunlitK = c.priorSun;
                s.shadedK = c.priorShade;
                if (!validSolar) s.solar = 0;
                s.retainedPreviousState = true;
                local.failed = true;
            }
        });
        failed |= committed.failed;
    };
    physical_flow::runEnergyStep(updateShortwave, solve, commit);
    if (fixedIterations > 0) return !failed;
    scene.energyIterations = iterations;
    scene.energyFinalized = scene.energyStateCommitted = true;
    scene.stabilityBracketIterations = std::max(iterations - 50, 0);
    scene.stabilityAvailable = most && ex.friction > 0;
    scene.stabilityHeight = ex.height;
    scene.inverseObukhov = ex.inverseL;
    scene.frictionVelocity = ex.friction;
    scene.sceneSensibleHeat = ex.sensible;
    scene.sceneConvectiveVelocity = ex.gust;
    return !failed;
}

} // namespace histream::voxeleb

#pragma pop_macro("max")
#pragma pop_macro("min")
