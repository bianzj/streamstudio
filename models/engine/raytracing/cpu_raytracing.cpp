// 原生 CPU 光追：校验不透明朗伯场景，按视角并行采样，再复用正射或透视图像输出流程。

#include "../shared/io/engine_environment.h"
#include "cpu_raytracing.h"

#include "../shared/physics/atmosphere_lut.h"
#include "../shared/compute/cpu_executor.h"
#include "cpu_ray_bvh.h"
#include "cpu_ray_sampling.h"
#include "raytracing.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace histream::raytracing {
namespace {

constexpr float pi = 3.14159265358979323846f;
constexpr float inversePi = 1.0f / pi;
constexpr float epsilon = 1.0e-8f;
// The non-periodic Vulkan rays use OUTER for shadow/sky visibility and
// INFINITY for the closest intersection (shader/global.glsl).
constexpr float visibilityRangeM = 10000.0f;
constexpr float intersectionRangeM = 1.0e32f;

// 对 CPU 路径无法满足的输入约束抛出带模式前缀的参数错误。
void require(bool condition, const char* detail)
{
    if (!condition) throw std::invalid_argument(std::string("RayTracing native CPU: ") + detail);
}

// 将 GLM 三维量按原轴序转换为 CPU 求交接口的坐标。
Vector3 components(const glm::vec3& value) { return {value.x, value.y, value.z}; }

// 经网格索引取顶点位置，两级访问都检查下标范围。
glm::vec3 meshPosition(const ObjMesh& mesh, std::size_t index) { return mesh.vertices.at(mesh.indices.at(index)).pos; }

// 将 GLM 列主序矩阵的前三行转存为 CPU 仿射变换。
AffineTransform affine(const glm::mat4& matrix)
{
    AffineTransform result;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column) result.rows[row][column] = matrix[column][row];
    return result;
}

// 以局部三角形和正逆实例变换建立全场双层 BVH，供所有观测角共享。
TriangleBvh sceneBvh(const RaytracingIO& scene)
{
    std::vector<std::vector<Triangle>> meshes;
    for (const auto& mesh : scene.m_meshio->objMeshes) {
        require(mesh.indices.size() % 3 == 0, "non-triangle mesh index buffer");
        auto& triangles = meshes.emplace_back();
        triangles.reserve(mesh.indices.size() / 3);
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3)
            triangles.push_back({{components(meshPosition(mesh, i)), components(meshPosition(mesh, i + 1)),
                                  components(meshPosition(mesh, i + 2))}});
    }
    std::vector<Instance> instances;
    instances.reserve(scene.m_instanceio->instances.size());
    for (const auto& source : scene.m_instanceio->instances) {
        require(source.meshId >= 0, "invalid mesh instance");
        instances.push_back({static_cast<std::size_t>(source.meshId), affine(source.object2worldMatrix), affine(source.world2objectMatrix)});
    }
    return TriangleBvh(std::move(meshes), std::move(instances));
}

// 沿法线微移出射点，避免下一条射线因浮点舍入再次命中同一表面。
glm::vec3 offsetOrigin(const glm::vec3& point, const glm::vec3& normal)
{
    glm::vec3 result;
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(point[axis]) < 1.0f / 32.0f) {
            result[axis] = point[axis] + normal[axis] / 65536.0f;
        } else {
            std::uint32_t bits;
            std::memcpy(&bits, &point[axis], sizeof(bits));
            const auto ulps = static_cast<std::int32_t>(256.0f * normal[axis]);
            bits += static_cast<std::uint32_t>(point[axis] < 0 ? -ulps : ulps);
            std::memcpy(&result[axis], &bits, sizeof(bits));
        }
    }
    return result;
}

// 将均匀二维样本映射为局部法线半球上的余弦加权方向。
glm::vec3 cosineDirection(const std::array<float, 2>& uniform)
{
    const float a = 2.0f * uniform[0] - 1.0f, b = 2.0f * uniform[1] - 1.0f;
    if (a == 0.0f && b == 0.0f) return {0.0f, 0.0f, 1.0f};
    const bool first = a * a > b * b;
    const float radius = first ? a : b;
    const float angle = first ? pi / 4.0f * (b / a) : pi / 2.0f - pi / 4.0f * (a / b);
    const float x = radius * std::cos(angle), y = radius * std::sin(angle);
    return {x, y, std::sqrt((std::max)(0.0f, 1.0f - x * x - y * y))};
}

struct Surface {
    glm::vec3 point;
    glm::vec3 normal;
    glm::vec3 tangent;
    glm::vec3 binormal;
    std::size_t spectrum;
    const Thermal& temperature;

    // 按切线、副切线和法线基底把局部散射方向转回世界空间。
    glm::vec3 world(const glm::vec3& local) const { return tangent * local.x + binormal * local.y + normal * local.z; }
    // 根据出射方向选择偏移法线的正负侧，得到次级射线的起点。
    glm::vec3 origin(const glm::vec3& direction) const
    {
        return offsetOrigin(point, glm::dot(normal, direction) > 0.0f ? normal : -normal);
    }
};

// 由实例和三角形命中恢复世界空间着色基底及对应光谱、热材料。
Surface shade(const RaytracingIO& scene, const TriangleHit& hit)
{
    const auto& instance = scene.m_instanceio->instances[hit.instance];
    const auto& mesh = scene.m_meshio->objMeshes[instance.meshId];
    const auto& link = scene.m_meshio->meshLinks[instance.meshId];
    const auto a = meshPosition(mesh, hit.triangle * 3), b = meshPosition(mesh, hit.triangle * 3 + 1), c = meshPosition(mesh, hit.triangle * 3 + 2);
    const float u = static_cast<float>(hit.u), v = static_cast<float>(hit.v);
    const glm::vec3 p = a * (1.0f - u - v) + b * u + c * v;
    const auto point = glm::vec3(instance.object2worldMatrix * glm::vec4(p, 1.0f));
    const auto normal = glm::normalize(glm::transpose(glm::mat3(instance.world2objectMatrix)) * glm::normalize(glm::cross(b - a, c - a)));
    require(std::isfinite(normal.x) && std::isfinite(normal.y) && std::isfinite(normal.z), "invalid transformed surface normal");
    const auto tangent = glm::normalize(std::abs(normal.z) > 0.99999f
        ? glm::vec3(-normal.x * normal.y, 1.0f - normal.y * normal.y, -normal.y * normal.z)
        : glm::vec3(-normal.x * normal.z, -normal.y * normal.z, 1.0f - normal.z * normal.z));
    return {point, normal, tangent, glm::cross(tangent, normal), static_cast<std::size_t>(link.spectralId),
            scene.m_meshio->thermals.at(link.thermalId)};
}

// 第一向量指向表面、第二向量离开表面，故法向投影异号表示位于同侧。
bool sameSide(const glm::vec3& first, const glm::vec3& second, const glm::vec3& normal)
{
    return glm::dot(first, normal) * glm::dot(second, normal) < 0.0f;
}

// 波长大于 50 时按 nm 输入并转换到 μm，其他值视为 μm。
float micrometres(float wave) { return wave > 50.0f ? wave / 1000.0f : wave; }

class RasterPaths {
public:
    // 初始化当前视角的照明参考量和各波段的热红外标志、天空辐亮度。
    RasterPaths(const RaytracingIO& scene, const TriangleBvh& bvh) : m_scene(scene), m_bvh(bvh),
        m_sun(glm::normalize(scene.light.direction)), m_reference(scene.light.direct * (std::max)(m_sun.y, 0.0f) + scene.light.diffuse * 0.5f)
    {
        for (const float wave : m_scene.waves) {
            const bool thermal = micrometres(wave) > 2.5f;
            m_thermal.push_back(thermal);
            m_skyRadiance.push_back(thermal ? atmospherePlanckRadiance(wave, m_scene.light.skyTemperature) : 0.0f);
            m_hasThermal = m_hasThermal || thermal;
        }
    }

    // 对单像元追踪多条路径，剔除非有限样本后按波段写入传感器结果。
    void render(std::size_t pixel, std::vector<float>& image, std::vector<float>& total,
                std::vector<float>& radiance, std::vector<float>& throughput,
                std::atomic<std::uint64_t>& nonFiniteValues, std::atomic<std::uint64_t>& nonFiniteSamples) const
    {
        const int width = m_scene.imageSize.x, height = m_scene.imageSize.y;
        const auto bands = m_scene.waves.size();
        const auto stride = static_cast<std::size_t>(width) * height;
        const auto column = static_cast<float>(pixel % width), row = static_cast<float>(pixel / width);
        PixelSampler sampler(static_cast<std::uint32_t>(pixel), static_cast<std::uint32_t>(m_scene.rtSeed), m_scene.rtSampler != 0);
        std::fill(total.begin(), total.end(), 0.0f);
        int covered = 0;
        // 按像元内抖动生成相机射线并追踪一次，保留与着色器一致的随机数消费顺序。
        const auto takeSample = [&](const std::array<float, 2>& jitter) {
            const auto ray = camera((column + jitter[0]) / width, (row + jitter[1]) / height);
            // Advance the two aperture draws retained in the GPU shader.
            sampler.uniform();
            sampler.uniform();
            if (!path(ray, sampler, radiance, throughput)) return;
            // A8-4：与 GPU（offline.rgen finiteSample）一致，任一波段非有限的样本整条丢弃、不计入 covered，
            //       避免一个 NaN 样本把整个像元的该波段均值变成 NaN 再被置 0；只统计丢弃数（逐视角 warning）。
            //       采样器序列已在 path 内推进，丢弃不改变后续样本；全为有限值时逐位不变。
            for (std::size_t band = 0; band < bands; ++band) {
                if (!std::isfinite(radiance[band])) {
                    nonFiniteSamples.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            ++covered;
            for (std::size_t band = 0; band < bands; ++band) total[band] += radiance[band];
        };
        for (int sample = 0; sample < m_scene.n_sample; ++sample) {
            sampler.sample(sample);
            takeSample(sampler.primary());
        }
        if (!covered) {
            for (std::uint32_t sample = 0; sample < 16; ++sample) {
                sampler.sample(static_cast<std::uint32_t>(m_scene.n_sample) + sample);
                takeSample({(sample % 4 + 0.5f) / 4.0f, (sample / 4 + 0.5f) / 4.0f});
            }
        }
        if (!covered) return;
        for (std::size_t band = 0; band < bands; ++band) {
            float value = total[band] / covered;
            if (!m_thermal[band]) value = m_reference > epsilon ? (std::max)(pi * value / m_reference, 0.0f) : 0.0f;
            else if (m_scene.isTemperature) value = value > epsilon ? atmosphereInversePlanckTemperature(m_scene.waves[band], value) : 0.0f;
            if (!std::isfinite(value)) {
                nonFiniteValues.fetch_add(1, std::memory_order_relaxed);
                value = 0.0f;
            }
            image[band * stride + pixel] = value;
        }
    }

private:
    struct Beam { glm::vec3 origin; glm::vec3 direction; };

    // 逆投影相机样点；正射改变起点而透视改变方向。
    Beam camera(float u, float v) const
    {
        const auto& sensor = m_scene.sensor;
        const glm::vec4 target = sensor.projInverse * glm::vec4(2.0f * u - 1.0f, 2.0f * v - 1.0f, 1.0f, 1.0f);
        if (sensor.focalDist < 0.0f) {
            return {glm::vec3(sensor.viewInverse * glm::vec4(target.x, target.y, 0, 1)),
                    glm::vec3(sensor.viewInverse * glm::vec4(0, 0, -1, 0))};
        }
        return {glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 0, 1)),
                glm::vec3(sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0))};
    }

    // 从偏移后的表面发出有限距离的可见性射线，命中即判为遮挡。
    bool shadow(const Surface& surface, const glm::vec3& direction) const
    {
        return m_bvh.occluded({components(surface.origin(direction)), components(direction), 0.001, visibilityRangeM});
    }

    // 沿朗伯反射路径逐波段累计照明或热发射；主射线直接落空时返回 false。
    bool path(Beam ray, PixelSampler& sampler, std::vector<float>& radiance, std::vector<float>& throughput) const
    {
        std::fill(radiance.begin(), radiance.end(), 0.0f);
        std::fill(throughput.begin(), throughput.end(), 1.0f);
        for (int depth = 0; depth < m_scene.maxDepth; ++depth) {
            if (depth >= 3) {
                const float survival = std::clamp(*std::max_element(throughput.begin(), throughput.end()), 0.05f, 1.0f);
                if (sampler.roulette(depth) >= survival) break;
                for (auto& weight : throughput) weight /= survival;
            }
            const auto hit = m_bvh.closestHit({components(ray.origin), components(ray.direction), 0.0001, intersectionRangeM});
            if (!hit) {
                if (depth == 0) return false;
                for (std::size_t band = 0; band < radiance.size(); ++band) radiance[band] += throughput[band] * m_skyRadiance[band];
                break;
            }
            const auto surface = shade(m_scene, *hit);
            const auto incoming = surface.point - ray.origin;
            const bool sunSameSide = sameSide(incoming, m_sun, surface.normal);
            const bool seesSun = (m_hasThermal || sunSameSide) && !shadow(surface, m_sun);
            const auto base = surface.spectrum * radiance.size();
            const auto& spectra = m_scene.m_meshio->spectrals;
            const float temperature = seesSun ? surface.temperature.sunlitTemperature : surface.temperature.shadedTemperature;
            const float direct = seesSun && sunSameSide ? m_scene.light.direct * std::abs(glm::dot(surface.normal, m_sun)) * inversePi : 0.0f;
            float diffuse = 0.0f;
            if (m_scene.light.diffuse > epsilon) {
                auto sky = surface.world(cosineDirection(sampler.scatter(depth, 1)));
                if (sky.y <= 0.0f) sky = -sky;
                if (sameSide(incoming, sky, surface.normal) && !shadow(surface, sky)) diffuse = m_scene.light.diffuse * 0.5f * inversePi;
            }
            const auto local = cosineDirection(sampler.scatter(depth, 2));
            auto direction = surface.world(local);
            if (!sameSide(incoming, direction, surface.normal)) direction = -direction;
            const float cosinePdf = local.z * inversePi;
            for (std::size_t band = 0; band < radiance.size(); ++band) {
                const auto& spectrum = spectra[base + band];
                if (m_thermal[band])
                    radiance[band] += throughput[band] * atmospherePlanckRadiance(m_scene.waves[band], temperature) * (1.0f - spectrum.reflectance);
                else
                    radiance[band] += throughput[band] * (direct + diffuse) * spectrum.reflectance;
                const float bsdfCosine = inversePi * spectrum.reflectance * local.z;
                throughput[band] *= cosinePdf > epsilon ? bsdfCosine / cosinePdf : bsdfCosine;
            }
            ray = {surface.origin(direction), direction};
        }
        return true;
    }

    const RaytracingIO& m_scene;
    const TriangleBvh& m_bvh;
    const glm::vec3 m_sun;
    const float m_reference;
    std::vector<bool> m_thermal;
    std::vector<float> m_skyRadiance;
    bool m_hasThermal = false;
};

} // namespace

// 排除不支持的投影、介质及材质，装载主机场景并检查多视角输出是否重名。
void prepareCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver)
{
    const auto& project = *input->m_pRaytracingXml;
    const auto& control = project.settingxml;
    const auto& sensor = project.sensorxml;
    require(!project.scenexml.background.isDEM && project.scenexml.background.angularEffectStrength == 0.0f,
        "requires a flat Lambertian background");
    require((sensor.projection == Projection::PARALLAL || sensor.projection == Projection::PERSPECTIVE) &&
        !sensor.viewAngles.empty() && !control.isUAVtrave && !stream_engine::environment("STREAM_ENGINE_SENSOR_CAMERA") &&
        !stream_engine::environment("STREAM_ENGINE_OBSERVER_MANIFEST"), "requires configured parallel or perspective views without UAV or external observers");
    require((sensor.isImage || sensor.isOrth) && !sensor.isAlbedo && !sensor.isDisplay && !sensor.isProcess &&
        !sensor.isRadiationProcess && !sensor.isEnergyProcess, "supports GeoTIFF image output only");
    require(!control.skyboxEnabled && !control.acceleratedRadiationSolver && control.periodicNeighborCount == 0 &&
        !project.atmospherexml.enabled, "requires traditional transport without atmosphere correction, periodic copies or skybox");
    const char* adaptive = stream_engine::environment("STREAM_ENGINE_RT_ADAPTIVE");
    const bool adaptiveEnabled = adaptive && *adaptive ? std::string(adaptive) != "0" : control.rtAdaptive;
    require(!adaptiveEnabled, "supports fixed Sobol or legacy PCG sampling without adaptive sampling");
    require(control.n_sample > 0 && control.maxDepth > 0 && !sensor.waves.empty(), "requires positive samples, path depth and sensor bands");
    for (const float wave : sensor.waves) {
        const float um = micrometres(wave);
        require(std::isfinite(um) && ((um >= 0.4f && um <= 2.5f) || um >= 6.0f), "supports 400–2500 nm and thermal bands at or above 6 micrometres");
    }
    for (const auto& spectrum : project.spectralxmls) {
        require(!spectrum.specularEnabled, "specular reflection is unavailable in this CPU path");
        require(!spectrum.physicalTextureEnabled ||
            !(spectrum.physicalTextureStrength > 0.0f || spectrum.physicalTextureRelativeStd > 0.0f),
            "physical reflectance textures are unavailable in this CPU path");
    }
    solver.upload(input, scene);
    require(scene->imageSize.x > 0 && scene->imageSize.y > 0 && !scene->angles.empty() &&
        !scene->m_instanceio->instances.empty() && !scene->m_meshio->objMeshes.empty(), "missing image dimensions, views or mesh instances");
    std::set<std::string> outputNames;
    for (const auto& angle : scene->angles) {
        require(std::isfinite(angle.sza) && std::isfinite(angle.saa) &&
            std::isfinite(angle.vza) && std::isfinite(angle.vaa), "view and sun angles must be finite");
        const auto name = FileIO::observationTiffName(angle, -1.0f, "", -1);
        if (!outputNames.insert(name).second)
            throw std::invalid_argument("RayTracing native CPU: multiple views would overwrite " + name);
    }
    for (const auto& instance : scene->m_instanceio->instances) {
        require(instance.meshId >= 0, "invalid mesh instance");
        const auto& link = scene->m_meshio->meshLinks.at(instance.meshId);
        const auto& thermal = scene->m_meshio->thermals.at(link.thermalId);
        require(link.angularEffectStrength == 0.0f && thermal.sunlitTemperature > 0.0f && std::isfinite(thermal.sunlitTemperature) &&
            thermal.shadedTemperature > 0.0f && std::isfinite(thermal.shadedTemperature), "requires Lambertian meshes with finite positive component temperatures");
        for (std::size_t band = 0; band < scene->waves.size(); ++band) {
            const auto& spectrum = scene->m_meshio->spectrals.at(link.spectralId * scene->waves.size() + band);
            require(spectrum.reflectance >= 0.0f && spectrum.reflectance <= 1.0f && spectrum.transmittance == 0.0f &&
                spectrum.specularFraction == 0.0f, "requires opaque Lambertian materials in all sensor bands");
        }
    }
    scene->projectDir = project.projectDir;
}

// 共用场景 BVH 按视角并行成像；微波随视角输出，激光和毫米波在全部视角后执行。
int runCpuScene(std::shared_ptr<FileIO>& input, std::shared_ptr<RaytracingIO>& scene, Raytracing& solver, int threads)
{
    const auto tree = sceneBvh(*scene);
    const auto bands = scene->waves.size();
    const auto pixels = static_cast<std::size_t>(scene->imageSize.x) * scene->imageSize.y;
    require(pixels <= std::numeric_limits<std::uint32_t>::max() && pixels <= std::vector<float>().max_size() / bands,
        "raster exceeds CPU allocation or per-pixel sampler address range");
    std::vector<float> image(pixels * bands);
    std::filesystem::create_directories(scene->projectDir);
    std::cout << "RAYTRACING_CPU\tinstances=" << scene->m_instanceio->instances.size() << "\tthreads=" << threads
              << "\tsamples=" << scene->n_sample << "\tdepth=" << scene->maxDepth << "\tsampler=" << (scene->rtSampler ? "sobol" : "legacy") << std::endl;
    for (int view = 0; view < static_cast<int>(scene->angles.size()); ++view) {
        solver.m_pGeometry->updateHostAngle(*scene, view);
        std::fill(image.begin(), image.end(), 0.0f);
        const RasterPaths paths(*scene, tree);
        std::atomic<std::uint64_t> nonFiniteValues{0};
        std::atomic<std::uint64_t> nonFiniteSamples{0};  // A8-4：被丢弃的非有限路径样本数
        cpu::parallelRanges(pixels, 32, threads, [&](std::size_t begin, std::size_t end) {
            std::vector<float> total(bands), radiance(bands), throughput(bands);
            for (auto pixel = begin; pixel < end; ++pixel)
                paths.render(pixel, image, total, radiance, throughput, nonFiniteValues, nonFiniteSamples);
        });
        if (const std::uint64_t discarded = nonFiniteSamples.load(std::memory_order_relaxed); discarded > 0) {
            std::cerr << "stream-engine: warning: RayTracing CPU view " << view + 1 << " discarded "
                      << discarded << " non-finite path sample(s) from pixel averages\n";
        }
        const std::uint64_t dropped = nonFiniteValues.load(std::memory_order_relaxed);
        if (dropped > 0) {
            std::cerr << "stream-engine: warning: RayTracing CPU view " << view + 1 << " replaced "
                      << dropped << " non-finite sensor value(s) with 0\n";
        }
        if (input->m_pRaytracingXml->sensorxml.projection == Projection::PERSPECTIVE)
            solver.writePerspectiveImage(scene, input, image.data(), view);
        else
            solver.writeOrthImage(scene, input, image.data(), view);
        solver.outputMicrowave(scene, input, view);
        std::cout << "PROGRESS\t" << (static_cast<long long>(view + 1) * 100 / scene->angles.size())
                  << "\tRayTracing CPU view " << view + 1 << '/' << scene->angles.size() << std::endl;
    }
    // 配置级三维激光雷达：全部视角之后运行一次（未启用时直接返回；失败只写 warning）。
    solver.outputLidar(scene, input);
    solver.outputMmwave(scene, input);
    return 0;
}

} // namespace histream::raytracing
