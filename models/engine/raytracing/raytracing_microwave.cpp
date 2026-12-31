// ==========================================================================
// 文件：raytracing_microwave.cpp
// 功能：RayTracing 模式三维被动/主动微波 CPU 正演成像实现，详见 raytracing_microwave.h。
// ==========================================================================

#include "raytracing_microwave.h"

#include "cpu_ray_bvh.h"
#include "cpu_ray_sampling.h"
#include "raytracingio.h"
#include "../shared/compute/cpu_executor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>

namespace histream::raytracing {
namespace {

using histream::mw3d::SurfaceKind;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kRayRange = 1.0e32;
constexpr double kVisibilityRange = 10000.0;  // 与光学 CPU 路径阴影射线同一范围
constexpr double kDefaultSoilMoisture = 0.25; // 非 BSM 土壤：与体元/面元微波同一缺省
constexpr int kTransparent = -1;

// 将 GLM 射线坐标转换为 BVH 的三分量表示，不调整轴向。
Vector3 v3(const glm::vec3& v) { return {v.x, v.y, v.z}; }

// 把 GLM 矩阵前三行按行存储，适配微波射线使用的实例变换。
AffineTransform affine(const glm::mat4& matrix)
{
    AffineTransform result;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column) result.rows[row][column] = matrix[column][row];
    return result;
}

// 从索引流定位实际顶点，取局部空间三角形的位置分量。
glm::vec3 meshPosition(const ObjMesh& mesh, std::size_t index) { return mesh.vertices.at(mesh.indices.at(index)).pos; }

// 优先采用指定线程数，否则查询硬件并发能力。
int threadCount(int threads)
{
    if (threads > 0) return threads;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw ? static_cast<int>(hw) : 1;
}

}  // namespace

struct MicrowaveRenderer::Impl {
    const RaytracingIO* scene{nullptr};
    histream::mw3d::Config passive;
    histream::mw3d::RadarConfig radar;
    std::unique_ptr<TriangleBvh> bvh;
    std::vector<stream::MicrowaveAtmosphereBand> passiveAtm, radarAtm;

    // 一次命中的表面信息（世界坐标）。
    struct Surface {
        int kind{0};
        glm::vec3 point{0.0f};
        glm::vec3 normal{0.0f, 1.0f, 0.0f};  // 几何法向（未翻转）
        double soilMoisture{kDefaultSoilMoisture};
        const Thermal* thermal{nullptr};
        double distance{0.0};
    };

    // 从实例命中恢复表面法线、微波类别和材料属性，供主动与被动路径共用。
    Surface surfaceAt(const TriangleHit& hit) const
    {
        const auto& instance = scene->m_instanceio->instances[hit.instance];
        const auto meshId = static_cast<std::size_t>(instance.meshId);
        const auto& mesh = scene->m_meshio->objMeshes[meshId];
        const auto& link = scene->m_meshio->meshLinks[meshId];
        const auto a = meshPosition(mesh, hit.triangle * 3), b = meshPosition(mesh, hit.triangle * 3 + 1),
                   c = meshPosition(mesh, hit.triangle * 3 + 2);
        const float u = static_cast<float>(hit.u), v = static_cast<float>(hit.v);
        Surface s;
        s.point = glm::vec3(instance.object2worldMatrix * glm::vec4(a * (1.0f - u - v) + b * u + c * v, 1.0f));
        const glm::vec3 n = glm::transpose(glm::mat3(instance.world2objectMatrix)) * glm::cross(b - a, c - a);
        const float len = glm::length(n);
        s.normal = len > 0.0f && std::isfinite(len) ? n / len : glm::vec3(0.0f, 1.0f, 0.0f);
        s.kind = meshId < scene->microwaveKindByMesh.size() ? scene->microwaveKindByMesh[meshId]
                                                            : static_cast<int>(SurfaceKind::Other);
        const float smc = meshId < scene->microwaveSoilMoistureByMesh.size() ? scene->microwaveSoilMoistureByMesh[meshId] : -1.0f;
        s.soilMoisture = std::isfinite(smc) && smc >= 0.0f ? static_cast<double>(smc) : kDefaultSoilMoisture;
        if (link.thermalId >= 0 && static_cast<std::size_t>(link.thermalId) < scene->m_meshio->thermals.size())
            s.thermal = &scene->m_meshio->thermals[static_cast<std::size_t>(link.thermalId)];
        s.distance = hit.distance;
        return s;
    }

    // 表面温度：有太阳且未被遮挡取受光温度，否则阴影温度（与光学 CPU 路径同一判据）；缺失时 295 K。
    double temperatureK(const Surface& s, const glm::vec3& sun, bool sunUp) const
    {
        if (!s.thermal) return 295.0;
        const float tLit = s.thermal->sunlitTemperature, tShd = s.thermal->shadedTemperature;
        const bool okLit = std::isfinite(tLit) && tLit >= 100.0f && tLit <= 450.0f;
        const bool okShd = std::isfinite(tShd) && tShd >= 100.0f && tShd <= 450.0f;
        if (okLit && okShd) {
            bool lit = false;
            if (sunUp) {
                const glm::vec3 toward = glm::dot(s.normal, sun) >= 0.0f ? s.normal : -s.normal;
                const glm::vec3 start = s.point + 1.0e-3f * toward;
                lit = !bvh->occluded({v3(start), v3(sun), 1.0e-3, kVisibilityRange});
            }
            return lit ? tLit : tShd;
        }
        if (okLit) return tLit;
        if (okShd) return tShd;
        return 295.0;
    }

    // 主动微波只在水体介电中用到温度：取受光/阴影均值、不追阴影射线（与 FacetRT/FacetEB 的 SAR 同一取法）。
    double meanTemperatureK(const Surface& s) const
    {
        if (!s.thermal) return 293.15;
        return histream::mw3d::radarSurfaceTemperatureK(s.thermal->sunlitTemperature, s.thermal->shadedTemperature);
    }

    // 沿射线穿过透明介质与植被叶片，直到第一个不透明面。vegetation(abs|n·d|) 由调用方累计光深。
    template <class OnLeaf>
    bool walk(const glm::vec3& origin, const glm::vec3& dir, int maxLeafHits, OnLeaf&& onLeaf, Surface& opaque) const
    {
        Ray ray{v3(origin), v3(dir), 1.0e-4, kRayRange};
        for (int step = 0; step < maxLeafHits; ++step) {
            const auto hit = bvh->closestHit(ray);
            if (!hit) return false;
            const Surface s = surfaceAt(*hit);
            if (s.kind == kTransparent) { ray.minimum = hit->distance + 1.0e-4; continue; }
            if (s.kind == static_cast<int>(SurfaceKind::Vegetation)) {
                onLeaf(s, std::max(std::abs(static_cast<double>(glm::dot(s.normal, dir))), 0.15));
                ray.minimum = hit->distance + 1.0e-4;
                continue;
            }
            opaque = s;
            if (glm::dot(opaque.normal, -dir) < 0.0f) opaque.normal = -opaque.normal;  // 朝向入射方一侧
            return true;
        }
        return false;
    }

    // 与光学 CPU 路径（RasterPaths::camera）同一相机：focalDist < 0 为平行投影。
    static void cameraRay(const SensorMatrix& sensor, float u, float v, glm::vec3& origin, glm::vec3& dir)
    {
        const glm::vec4 target = sensor.projInverse * glm::vec4(2.0f * u - 1.0f, 2.0f * v - 1.0f, 1.0f, 1.0f);
        if (sensor.focalDist < 0.0f) {
            origin = glm::vec3(sensor.viewInverse * glm::vec4(target.x, target.y, 0, 1));
            dir = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(0, 0, -1, 0)));
        } else {
            origin = glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 0, 1));
            dir = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
        }
    }
};

// 保存场景引用和两类微波配置，构建各观测角复用的网格求交结构。
MicrowaveRenderer::MicrowaveRenderer(const RaytracingIO& scene, const histream::mw3d::Config& passive,
                                     const histream::mw3d::RadarConfig& radar)
    : m_impl(std::make_unique<Impl>())
{
    m_impl->scene = &scene;
    m_impl->passive = passive;
    m_impl->radar = radar;
    std::vector<std::vector<Triangle>> meshes;
    for (const auto& mesh : scene.m_meshio->objMeshes) {
        if (mesh.indices.size() % 3 != 0) throw std::runtime_error("RayTracing microwave: non-triangle mesh index buffer");
        auto& triangles = meshes.emplace_back();
        triangles.reserve(mesh.indices.size() / 3);
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3)
            triangles.push_back({{v3(meshPosition(mesh, i)), v3(meshPosition(mesh, i + 1)), v3(meshPosition(mesh, i + 2))}});
    }
    std::vector<Instance> instances;
    instances.reserve(scene.m_instanceio->instances.size());
    for (const auto& source : scene.m_instanceio->instances) {
        if (source.meshId < 0) throw std::runtime_error("RayTracing microwave: invalid mesh instance");
        instances.push_back({static_cast<std::size_t>(source.meshId), affine(source.object2worldMatrix), affine(source.world2objectMatrix)});
    }
    m_impl->bvh = std::make_unique<TriangleBvh>(std::move(meshes), std::move(instances));
    std::vector<double> freqs;
    for (const auto& b : passive.bands) freqs.push_back(b.frequencyGHz);
    if (passive.enabled) m_impl->passiveAtm = stream::buildMicrowaveAtmosphere(passive.atmosphere, freqs);
    freqs.clear();
    for (const auto& b : radar.bands) freqs.push_back(b.frequencyGHz);
    if (radar.enabled) m_impl->radarAtm = stream::buildMicrowaveAtmosphere(radar.atmosphere, freqs);
}

// 释放渲染器私有的求交结构；借用的场景仍由调用方管理。
MicrowaveRenderer::~MicrowaveRenderer() = default;

// 在相机网格追踪植被、地表和天空的辐射贡献，输出被动微波观测。
std::vector<float> MicrowaveRenderer::renderPassive(const SensorMatrix& sensor, const LightSet& light, int threads) const
{
    const auto& d = *m_impl;
    const auto& cfg = d.passive;
    const int width = d.scene->imageSize.x, height = d.scene->imageSize.y;
    const std::size_t pixels = static_cast<std::size_t>(std::max(width, 0)) * static_cast<std::size_t>(std::max(height, 0));
    const std::size_t nb = cfg.bands.size();
    std::vector<float> output(pixels * nb * 2U, std::numeric_limits<float>::quiet_NaN());
    if (!cfg.enabled || nb == 0 || pixels == 0) return output;
    const int samples = std::clamp(cfg.samples, 1, 64);
    const int maxLeafHits = std::clamp(cfg.maxLeafHits, 1, 256);
    const glm::vec3 sun = glm::normalize(light.direction);
    const bool sunUp = sun.y > 0.0f;
    const auto& atm = d.passiveAtm;
    // 按波段与射线向上分量求经过大气的天空亮温。
    const auto sky = [&](std::size_t b, float upY) { return histream::mw3d::skyBrightnessAlong(atm, b, cfg.skyBrightnessK, upY); };

    struct Path { std::vector<double> gamma, tbUp, cumVwc; };
    // 植被叶片：单程 τ–ω，按天顶等价 VWC 限幅（与体元/面元同一写法）。
    const auto leafStep = [&](Path& p, const Impl::Surface& leaf, double absCos, double muEff, const glm::vec3& sun_, bool up) {
        const double tv = d.temperatureK(leaf, sun_, up);
        for (std::size_t b = 0; b < nb; ++b) {
            const auto& mb = cfg.bands[b];
            const double rawNadir = (mb.vwcPerLai / absCos) * muEff;
            const double used = std::min(rawNadir, std::max(0.0, mb.maxVwc - p.cumVwc[b]));
            p.cumVwc[b] += used;
            const double dTau = mb.bFactor * (used / muEff);
            if (!(dTau > 0.0)) continue;
            const double g = std::exp(-dTau);
            p.tbUp[b] += p.gamma[b] * (1.0 - mb.omega) * (1.0 - g) * tv;
            p.gamma[b] *= g;
        }
    };

    cpu::parallelRanges(pixels, 32, threadCount(threads), [&](std::size_t begin, std::size_t end) {
        Path primary, secondary;
        std::vector<double> sum(nb * 2U), ray(nb * 2U);
        for (std::size_t pixel = begin; pixel < end; ++pixel) {
            const int col = static_cast<int>(pixel % static_cast<std::size_t>(width));
            const int row = static_cast<int>(pixel / static_cast<std::size_t>(width));
            std::fill(sum.begin(), sum.end(), 0.0);
            int hits = 0;
            PixelSampler sampler(static_cast<std::uint32_t>(pixel), 0x51a7u, false);
            for (int s = 0; s < samples; ++s) {
                sampler.sample(static_cast<std::uint32_t>(s));
                const auto jitter = sampler.primary();
                glm::vec3 origin, dir;
                Impl::cameraRay(sensor, (col + jitter[0]) / width, (row + jitter[1]) / height, origin, dir);
                primary.gamma.assign(nb, 1.0); primary.tbUp.assign(nb, 0.0); primary.cumVwc.assign(nb, 0.0);
                const double muEff = std::max(std::abs(static_cast<double>(dir.y)), 0.05);
                bool touched = false;
                Impl::Surface surf;
                const bool hitOpaque = d.walk(origin, dir, maxLeafHits, [&](const Impl::Surface& leaf, double absCos) {
                    touched = true;
                    leafStep(primary, leaf, absCos, muEff, sun, sunUp);
                }, surf);
                if (!hitOpaque && !touched) {
                    if (dir.y > 1.0e-3f) {  // 透视相机朝上的天空像元
                        for (std::size_t b = 0; b < nb; ++b) ray[2 * b] = ray[2 * b + 1] = sky(b, dir.y);
                    } else continue;
                } else if (!hitOpaque) {
                    for (std::size_t b = 0; b < nb; ++b) {
                        const double tb = primary.tbUp[b] + primary.gamma[b] * sky(b, dir.y);
                        ray[2 * b] = ray[2 * b + 1] = tb;
                    }
                } else {
                    const glm::vec3 view = -dir;
                    const double localInc = std::acos(std::clamp(static_cast<double>(glm::dot(surf.normal, view)), 0.0, 1.0)) * (180.0 / stream::kPi);
                    const double ts = d.temperatureK(surf, sun, sunUp);
                    // 一次镜面二次射线：冠层下行发射 + 相邻不透明面二次发射 + 天空/大气下行。
                    const glm::vec3 refl = glm::normalize(dir - 2.0f * glm::dot(dir, surf.normal) * surf.normal);
                    secondary.gamma.assign(nb, 1.0); secondary.tbUp.assign(nb, 0.0); secondary.cumVwc.assign(nb, 0.0);
                    const double muEff2 = std::max(std::abs(static_cast<double>(refl.y)), 0.05);
                    Impl::Surface surf2;
                    const bool sec = d.walk(surf.point + 1.0e-3f * surf.normal, refl, maxLeafHits,
                        [&](const Impl::Surface& leaf, double absCos) { leafStep(secondary, leaf, absCos, muEff2, sun, sunUp); }, surf2);
                    double secInc = 0.0, secTs = 295.0;
                    glm::vec3 refl2(0.0f, 1.0f, 0.0f);
                    if (sec) {
                        secInc = std::acos(std::clamp(static_cast<double>(glm::dot(surf2.normal, -refl)), 0.0, 1.0)) * (180.0 / stream::kPi);
                        secTs = d.temperatureK(surf2, sun, sunUp);
                        refl2 = glm::normalize(refl - 2.0f * glm::dot(refl, surf2.normal) * surf2.normal);
                    }
                    const std::array<double, 3> viewArr{view.x, view.y, view.z};
                    const std::array<double, 3> normArr{surf.normal.x, surf.normal.y, surf.normal.z};
                    bool ok = true;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const auto& mb = cfg.bands[b];
                        const auto e = histream::mw3d::evaluateOpaqueSurface(static_cast<SurfaceKind>(surf.kind), mb, cfg, localInc, ts, surf.soilMoisture);
                        if (!e.ok) { ok = false; break; }
                        double downH = secondary.tbUp[b] + secondary.gamma[b] * sky(b, refl.y);
                        double downV = downH;
                        if (sec) {
                            const auto e2 = histream::mw3d::evaluateOpaqueSurface(static_cast<SurfaceKind>(surf2.kind), mb, cfg, secInc, secTs, surf2.soilMoisture);
                            if (e2.ok) {
                                const double sky2 = sky(b, refl2.y);
                                const auto rot2 = stream::microwaveRotatePolarization(
                                    e2.eh * secTs + e2.rh * sky2, e2.ev * secTs + e2.rv * sky2,
                                    {-refl.x, -refl.y, -refl.z}, {surf2.normal.x, surf2.normal.y, surf2.normal.z}, normArr);
                                downH = secondary.tbUp[b] + secondary.gamma[b] * rot2[0];
                                downV = secondary.tbUp[b] + secondary.gamma[b] * rot2[1];
                            }
                        }
                        const auto glob = stream::microwaveRotatePolarization(e.eh * ts + e.rh * downH, e.ev * ts + e.rv * downV, viewArr, normArr);
                        ray[2 * b] = primary.tbUp[b] + primary.gamma[b] * glob[0];
                        ray[2 * b + 1] = primary.tbUp[b] + primary.gamma[b] * glob[1];
                    }
                    if (!ok) continue;
                }
                if (!atm.empty() && dir.y < 0.0f) {
                    // 大气顶（朝下的视线）：T_up + Γ·T_B。透视相机朝上的天空像元为传感器处的下行亮温，不再叠加上行项。
                    const double vz = histream::mw3d::viewZenithFromRay(dir.y);
                    for (std::size_t b = 0; b < nb; ++b) {
                        const auto a = atm[b].at(vz);
                        ray[2 * b] = a.upwellingK + a.transmittance * ray[2 * b];
                        ray[2 * b + 1] = a.upwellingK + a.transmittance * ray[2 * b + 1];
                    }
                }
                bool finite = true;
                for (double x : ray) if (!std::isfinite(x)) { finite = false; break; }
                if (!finite) continue;
                for (std::size_t k = 0; k < ray.size(); ++k) sum[k] += ray[k];
                ++hits;
            }
            if (hits > 0)
                for (std::size_t k = 0; k < sum.size(); ++k) output[k * pixels + pixel] = static_cast<float>(sum[k] / hits);
        }
    });
    return output;
}

// 在相机网格求取植被和硬表面的主动散射回波，返回雷达波段影像。
std::vector<float> MicrowaveRenderer::renderRadar(const SensorMatrix& sensor, int threads) const
{
    const auto& d = *m_impl;
    const auto& cfg = d.radar;
    const int width = d.scene->imageSize.x, height = d.scene->imageSize.y;
    const std::size_t pixels = static_cast<std::size_t>(std::max(width, 0)) * static_cast<std::size_t>(std::max(height, 0));
    const std::size_t nb = cfg.bands.size();
    std::vector<float> output(pixels * nb * 3U, std::numeric_limits<float>::quiet_NaN());
    if (!cfg.enabled || nb == 0 || pixels == 0) return output;
    const int samples = std::clamp(cfg.samples, 1, 64);
    const int maxLeafHits = std::clamp(cfg.maxLeafHits, 1, 256);
    const auto& atm = d.radarAtm;

    struct Path { std::vector<double> tau2, vegCo, vegCross, cumVwc; };
    // 叶片 Water Cloud：双程衰减 + 体散射（与体元/面元同一写法）；accumulate=false 只累计衰减（二面角二次射线）。
    const auto leafStep = [&](Path& p, double absCos, double muEff, bool accumulate) {
        for (std::size_t b = 0; b < nb; ++b) {
            const auto& rb = cfg.bands[b];
            const double rawNadir = (rb.vwcPerLai / absCos) * muEff;
            const double used = std::min(rawNadir, std::max(0.0, rb.maxVwc - p.cumVwc[b]));
            if (!(used > 0.0)) continue;
            p.cumVwc[b] += used;
            const double seg = std::exp(-2.0 * rb.wcmB * (used / muEff));
            if (accumulate) {
                const double w = p.tau2[b] * muEff * (1.0 - seg);
                p.vegCo[b] += w * rb.wcmACo;
                p.vegCross[b] += w * rb.wcmACross;
            }
            p.tau2[b] *= seg;
        }
    };
    // 新路径从透过率为一、植被回波与累积含水量为零开始。
    const auto reset = [&](Path& p) { p.tau2.assign(nb, 1.0); p.vegCo.assign(nb, 0.0); p.vegCross.assign(nb, 0.0); p.cumVwc.assign(nb, 0.0); };

    cpu::parallelRanges(pixels, 32, threadCount(threads), [&](std::size_t begin, std::size_t end) {
        Path primary, secondary;
        std::vector<double> sum(nb * 3U), lin(nb * 3U);
        for (std::size_t pixel = begin; pixel < end; ++pixel) {
            const int col = static_cast<int>(pixel % static_cast<std::size_t>(width));
            const int row = static_cast<int>(pixel / static_cast<std::size_t>(width));
            std::fill(sum.begin(), sum.end(), 0.0);
            int hits = 0;
            PixelSampler sampler(static_cast<std::uint32_t>(pixel), 0x73a9u, false);
            for (int s = 0; s < samples; ++s) {
                sampler.sample(static_cast<std::uint32_t>(s));
                const auto jitter = sampler.primary();
                glm::vec3 origin, dir;
                Impl::cameraRay(sensor, (col + jitter[0]) / width, (row + jitter[1]) / height, origin, dir);
                reset(primary);
                const double muEff = std::max(std::abs(static_cast<double>(dir.y)), 0.05);
                bool touched = false;
                Impl::Surface surf;
                const bool hitOpaque = d.walk(origin, dir, maxLeafHits, [&](const Impl::Surface&, double absCos) {
                    touched = true;
                    leafStep(primary, absCos, muEff, true);
                }, surf);
                if (!hitOpaque && !touched) continue;
                if (!hitOpaque) {
                    for (std::size_t b = 0; b < nb; ++b) {
                        lin[3 * b] = primary.vegCo[b];
                        lin[3 * b + 1] = primary.vegCross[b];
                        lin[3 * b + 2] = primary.vegCo[b];
                    }
                } else {
                    const glm::vec3 view = -dir;
                    const double localInc = std::acos(std::clamp(static_cast<double>(glm::dot(surf.normal, view)), 0.0, 1.0)) * (180.0 / stream::kPi);
                    const double ts = d.meanTemperatureK(surf);
                    // 二面角：沿镜面方向追二次射线，第二面再反射回雷达方向时计入强回波。
                    const glm::vec3 refl = glm::normalize(dir - 2.0f * glm::dot(dir, surf.normal) * surf.normal);
                    reset(secondary);
                    const double muEff2 = std::max(std::abs(static_cast<double>(refl.y)), 0.05);
                    Impl::Surface surf2;
                    bool dihedral = false;
                    double secInc = 0.0, secTs = 293.15, weight = 0.0;
                    if (cfg.dihedralGain > 0.0 &&
                        d.walk(surf.point + 1.0e-3f * surf.normal, refl, maxLeafHits,
                               [&](const Impl::Surface&, double absCos) { leafStep(secondary, absCos, muEff2, false); }, surf2)) {
                        secInc = std::acos(std::clamp(static_cast<double>(glm::dot(surf2.normal, -refl)), 0.0, 1.0)) * (180.0 / stream::kPi);
                        const glm::vec3 refl2 = glm::normalize(refl - 2.0f * glm::dot(refl, surf2.normal) * surf2.normal);
                        weight = histream::mw3d::radarDihedralWeight(static_cast<double>(glm::dot(refl2, view)), cfg);
                        if (weight > 0.0) { dihedral = true; secTs = d.meanTemperatureK(surf2); }
                    }
                    const std::array<double, 3> viewArr{view.x, view.y, view.z};
                    const std::array<double, 3> normArr{surf.normal.x, surf.normal.y, surf.normal.z};
                    bool ok = true;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const auto& rb = cfg.bands[b];
                        const auto e = histream::mw3d::evaluateOpaqueRadarSurface(static_cast<SurfaceKind>(surf.kind), rb, cfg, localInc, ts, surf.soilMoisture);
                        if (!e.ok) { ok = false; break; }
                        double vv = e.vv, vh = e.vh, hh = e.hh;
                        if (dihedral) {
                            const auto r1 = histream::mw3d::evaluateOpaqueRadarReflectivity(static_cast<SurfaceKind>(surf.kind), rb, cfg, localInc, ts, surf.soilMoisture);
                            const auto r2 = histream::mw3d::evaluateOpaqueRadarReflectivity(static_cast<SurfaceKind>(surf2.kind), rb, cfg, secInc, secTs, surf2.soilMoisture);
                            const double w = secondary.tau2[b] * weight;
                            const double dbHh = w * r1[0] * r2[0], dbVv = w * r1[1] * r2[1];
                            hh += dbHh;
                            vv += dbVv;
                            vh += stream::kRadarDihedralCrossRatio * 0.5 * (dbHh + dbVv);
                        }
                        const auto glob = stream::radarRotateBackscatter(vv, vh, hh, viewArr, normArr);
                        lin[3 * b] = primary.vegCo[b] + primary.tau2[b] * glob[0];
                        lin[3 * b + 1] = primary.vegCross[b] + primary.tau2[b] * glob[1];
                        lin[3 * b + 2] = primary.vegCo[b] + primary.tau2[b] * glob[2];
                    }
                    if (!ok) continue;
                }
                if (!atm.empty()) {
                    const double vz = histream::mw3d::viewZenithFromRay(dir.y);
                    for (std::size_t b = 0; b < nb; ++b) {
                        const double t = atm[b].at(vz).transmittance;
                        for (std::size_t p = 0; p < 3; ++p) lin[3 * b + p] *= t * t;  // 双程大气衰减
                    }
                }
                bool finite = true;
                for (double x : lin) if (!std::isfinite(x)) { finite = false; break; }
                if (!finite) continue;
                for (std::size_t k = 0; k < lin.size(); ++k) sum[k] += lin[k];
                ++hits;
            }
            if (hits == 0) continue;
            for (std::size_t k = 0; k < sum.size(); ++k) {
                double value = sum[k] / hits;
                if (cfg.looks > 0) {
                    const std::uint64_t seed = (static_cast<std::uint64_t>(pixel) << 16U) ^
                                               (static_cast<std::uint64_t>(k) * 0x9e3779b97f4a7c15ULL);
                    value *= stream::radarSpeckleFactor(cfg.looks, seed);
                }
                output[k * pixels + pixel] = static_cast<float>(stream::radarLinearToDb(value));
            }
        }
    });
    return output;
}

}  // namespace histream::raytracing
