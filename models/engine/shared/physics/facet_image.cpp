// ==========================================================================
// 文件：facet_image.cpp
// 功能：面元引擎传感器成像的主机端：读取成像配置、构造相机、原生 CPU 渲染器（回退路径）、
//   逐视角调度（GPU → 失败回退 CPU）、天空像元与大气校正、写 GeoTIFF。说明见 facet_image.h。
// 与原服务端 JS 出图（server.mjs writeRadiosityTiffForAngle）的对应：相机拟合、正射映射、被观测侧、
//   文件名与波段名逐条相同；有意的差别：受光/阴影由太阳阴影线判定（原为太阳方向阴影光栅 + 容差），
//   天空像元与大气校正改用引擎 atmosphere_lut.h（与体元引擎同一实现；热红外天空由经验方向天空改为
//   2026-12-08 统一后的各向同性 Planck(T_sky)），透视投影里部分在相机后方的三角形也参与可见性。
// ==========================================================================
// projectjson.h（nlohmann）必须在 structs.h 之前：structs.h 定义了宏 N1/N2，会破坏 nlohmann 的模板参数名。
#include "../io/projectjson.h"
#include "../io/method_options.h"
#include "facet_image.h"

#include "atmosphere_lut.h"
#include "../compute/cpu_executor.h"
#include "../io/fileio.h"
#include "../../raytracing/cpu_ray_bvh.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <stdexcept>

namespace facetimage {
namespace {

using fvo::vec3;
constexpr double kPi = 3.14159265358979323846;

// 兼容微米和纳米输入，判断该波段是否走光学反射路径。
bool isOpticalWavelength(float wavelength)
{
    const float nanometers = wavelength <= 2.5f ? wavelength * 1000.0f : wavelength;
    return nanometers <= 2500.0f;
}

// 将 (0, 50] 范围的波长视作微米并转换为纳米。
float nanometers(float wavelength)
{
    return wavelength > 0.0f && wavelength <= 50.0f ? wavelength * 1000.0f : wavelength;
}

// JS Number → String 的写法：整数不带小数，其余取最短表示。
std::string numberText(float value)
{
    std::ostringstream text;
    text.precision(9);
    text << static_cast<double>(value);
    return text.str();
}

// 双精度三维向量（相机构造在主机上用双精度，与原 JS 一致，最后转 float 交给单源核）。
struct D3 { double x, y, z; };
// 按坐标差构造相机或几何点之间的位移。
D3 operator-(const D3& a, const D3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
// 以标量同步缩放三维坐标。
D3 operator*(double s, const D3& a) { return {s * a.x, s * a.y, s * a.z}; }
// 计算两向量的内积，用于投影与长度计算。
double dot(const D3& a, const D3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
// 以右手叉积构造相机或表面的法向。
D3 cross(const D3& a, const D3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
// 从自内积求三维向量的欧氏模长。
double length(const D3& a) { return std::sqrt(dot(a, a)); }
// 将方向单位化，近零或非法模长时使用指定备用方向。
D3 normalized(const D3& a, const D3& fallback)
{
    const double l = length(a);
    return l > 1e-9 ? (1.0 / l) * a : fallback;
}
// 将双精度相机向量转换为共享视图核使用的单精度向量。
vec3 toFloat(const D3& a) { return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)}; }

// 把以度为单位的天顶角和方位角转换为世界方向。
D3 directionFromAngles(double zenithDegrees, double azimuthDegrees)
{
    const double zenith = (std::isfinite(zenithDegrees) ? zenithDegrees : 0.0) * kPi / 180.0;
    const double azimuth = (std::isfinite(azimuthDegrees) ? azimuthDegrees : 0.0) * kPi / 180.0;
    return {std::sin(zenith) * std::cos(azimuth), std::cos(zenith), std::sin(zenith) * std::sin(azimuth)};
}

// 相机基：平行投影 up 优先取“北”（+X）在像面上的投影，透视投影 up 优先取世界向上；退化时用备选。
void cameraBasis(const D3& forward, bool perspective, D3& right, D3& up)
{
    const D3 north{1, 0, 0}, worldUp{0, 1, 0};
    const D3 preferred = perspective ? worldUp : north;
    const D3 fallback = perspective ? north : worldUp;
    D3 candidate = preferred - dot(preferred, forward) * forward;
    if (length(candidate) <= 1e-9) candidate = fallback - dot(fallback, forward) * forward;
    candidate = normalized(candidate, {1, 0, 0});
    right = normalized(cross(forward, candidate), {0, 0, 1});
    up = normalized(cross(right, forward), candidate);
}

} // namespace

// ---------------------------------------------------------------- 配置
Settings readSettings(const ProjectJson& project, bool energyBalance, const std::vector<float>& wavelengths)
{
    Settings settings;
    const auto& sensor = project.sensor();
    const auto& light = project.light();
    const auto& scene = project.scene();
    settings.energyBalance = energyBalance;
    settings.enabled = ProjectJson::boolean(sensor, "image", true);
    settings.temperatureOutput = energyBalance && ProjectJson::boolean(sensor, "temperature", false);
    const auto positive = [](float value, int fallback) {
        const long rounded = std::lround(value);
        return std::isfinite(value) && rounded > 0 ? static_cast<int>(rounded) : fallback;
    };
    settings.width = positive(ProjectJson::number(sensor, "x", 512.0f), 512);
    settings.height = positive(ProjectJson::number(sensor, "y", 512.0f), 512);
    std::string projection = ProjectJson::string(sensor, "projection", "parallel");
    std::transform(projection.begin(), projection.end(), projection.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    settings.perspective = projection == "perspective" || projection == "central" || projection == "center";
    const float fov = ProjectJson::number(sensor, "fov", 60.0f);
    settings.fov = std::clamp(std::isfinite(fov) && fov != 0.0f ? fov : 60.0f, 0.1f, 120.0f);
    const float sceneWidth = std::max(1e-6f, ProjectJson::number(scene, "x", 1.0f));
    const float sceneDepth = std::max(1e-6f, ProjectJson::number(scene, "y", 1.0f));
    const float px = ProjectJson::number(sensor, "positionX", std::numeric_limits<float>::quiet_NaN());
    const float py = ProjectJson::number(sensor, "positionY", std::numeric_limits<float>::quiet_NaN());
    const float pz = ProjectJson::number(sensor, "height", std::numeric_limits<float>::quiet_NaN());
    settings.sensorWorld = std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)
        ? std::array<float, 3>{px, py, pz} : std::array<float, 3>{sceneWidth / 2.0f, sceneDepth / 2.0f, 3000.0f};
    if (settings.perspective) {
        settings.viewAngles = {{std::clamp(ProjectJson::number(sensor, "vza", 0.0f), 0.0f, 89.999f),
                                ProjectJson::number(sensor, "vaa", 0.0f)}};
    } else {
        settings.viewAngles = project.viewAngles();
        if (settings.viewAngles.empty()) settings.viewAngles = {{0.0f, 0.0f}};
    }
    settings.wavelengths = wavelengths;
    settings.thermalOutputWavelength = 10500.0f;
    for (const float wavelength : wavelengths)
        if (!isOpticalWavelength(wavelength)) { settings.thermalOutputWavelength = wavelength; break; }
    // 大气：规则与体元引擎 fileio_json.cpp readAtmosphere 相同。
    const auto& atmosphere = project.atmosphere();
    settings.atmosphere.enabled = ProjectJson::boolean(atmosphere, "enabled", false);
    settings.atmosphere.model = ProjectJson::string(atmosphere, "model", "midlatitude-summer");
    if (settings.atmosphere.model != "tropical" && settings.atmosphere.model != "midlatitude-summer" &&
        settings.atmosphere.model != "midlatitude-winter")
        settings.atmosphere.model = "midlatitude-summer";
    // 2026-12-15：水汽 / 能见度范围取 atmosphere_range（全引擎同一组值 [0, 20] g cm-2、[0.5, 200] km；原 [0.5, 5]、[10, 50]）。
    settings.atmosphere.waterVapor = static_cast<float>(atmosphere_range::clampWaterVapor(ProjectJson::number(atmosphere, "waterVapor", 2.0f)));
    settings.atmosphere.aerosol = ProjectJson::string(atmosphere, "aerosol", "rural");
    if (settings.atmosphere.aerosol != "rural" && settings.atmosphere.aerosol != "urban") settings.atmosphere.aerosol = "rural";
    settings.atmosphere.visibility = static_cast<float>(atmosphere_range::clampVisibility(ProjectJson::number(atmosphere, "visibility", 23.0f)));
    settings.atmosphere.lutFile = project.resolve(ProjectJson::string(atmosphere, "lutFile",
        "assets/atmosphere/simple_modtran_lut.bin")).string();
    settings.skyTemperature = std::clamp(ProjectJson::number(light, "skyTemperature", 250.0f), 100.0f, 400.0f);
    settings.skyAngularModel = stream::unified::optionCode(
        method_options::controlOption<stream::unified::SkyAngularModel>(project.control()));
    settings.rtSunZenith = ProjectJson::number(light, "zenith", 0.0f);
    settings.rtSunAzimuth = ProjectJson::number(light, "azimuth", 0.0f);
    settings.microwave = project.microwaveConfig();
    settings.radar = project.radarConfig();
    for (const auto& w : settings.microwave.warnings) std::cerr << "stream-engine: warning: " << w << '\n';
    for (const auto& w : settings.radar.warnings) std::cerr << "stream-engine: warning: " << w << '\n';
    return settings;
}

// 校验顶点数量与面元数，并补齐成像所需的场景派生数据。
void finalizeScene(SceneData& scene)
{
    if (!scene.vertices || scene.vertices->size() < size_t(scene.facetCount) * 3U)
        throw std::invalid_argument("facet image: vertex list shorter than facetCount*3");
    double radius = 1.0;
    for (const auto& vertex : *scene.vertices)
        radius = std::max(radius, std::sqrt(double(vertex.position[0]) * vertex.position[0] +
                                            double(vertex.position[1]) * vertex.position[1] +
                                            double(vertex.position[2]) * vertex.position[2]));
    scene.boundingRadius = static_cast<float>(radius);
    if (!scene.surfaceSlot.empty() && scene.surfaceSlot.size() != scene.facetCount)
        throw std::invalid_argument("facet image: surface slot table size mismatch");
    if (scene.textureFactor.size() != scene.facetCount) scene.textureFactor.assign(scene.facetCount, 1.0f);
    bool hapke = false;
    for (const SurfaceModel& surface : scene.surfaces) hapke = hapke || surface.kind == 2;
    const size_t tableFloats = size_t(FVO_HAPKE_BASES) * FVO_HAPKE_MUS + 2U * FVO_HAPKE_BASES;
    if (hapke && scene.hapkeTable.size() != tableFloats)
        throw std::invalid_argument("facet image: Hapke albedo table missing or of the wrong size");
}

namespace {

// Hapke 反照率表取值（下标与权重来自单源核 fvoHapke*Coord / fvoTableIndex；GPU 版在 facet_image.glsl）。
struct HapkeSamples { float bihemispherical, directionalView, directionalZenith, thermal; };
// 按基准参数和方向余弦插值 Hapke 表。
HapkeSamples sampleHapke(const std::vector<float>& table, float base, float muView, float muZenith, float emissivity)
{
    const int bases = FVO_HAPKE_BASES, mus = FVO_HAPKE_MUS;
    const float* directional = table.data();
    const float* bihemispherical = directional + size_t(bases) * mus;
    const float* thermal = bihemispherical + bases;
    const float x = fvo::fvoHapkeBaseCoord(base);
    const int b0 = fvo::fvoTableIndex(x, bases);
    const float fx = x - float(b0);
    const auto bilinear = [&](float mu) {
        const float y = fvo::fvoHapkeMuCoord(mu);
        const int m0 = fvo::fvoTableIndex(y, mus);
        const float fy = y - float(m0);
        const auto at = [&](int b, int m) { return directional[size_t(b) * mus + size_t(m)]; };
        return (1.0f - fx) * ((1.0f - fy) * at(b0, m0) + fy * at(b0, m0 + 1)) +
               fx * ((1.0f - fy) * at(b0 + 1, m0) + fy * at(b0 + 1, m0 + 1));
    };
    const float e = fvo::fvoHapkeEmissivityCoord(emissivity);
    const int e0 = fvo::fvoTableIndex(e, bases);
    const float fe = e - float(e0);
    return {(1.0f - fx) * bihemispherical[b0] + fx * bihemispherical[b0 + 1], bilinear(muView), bilinear(muZenith),
            (1.0f - fe) * thermal[e0] + fe * thermal[e0 + 1]};
}

} // namespace

// ---------------------------------------------------------------- 相机
namespace {

struct ViewCamera {
    fvo::FvoCamera camera{};
    float namingVza{0.0f};
    float namingVaa{0.0f};
};

// 根据成像设置与当前视角计算相机几何和投影参数。
ViewCamera makeCamera(const Settings& settings, const SceneData& scene, const std::array<float, 2>& viewAngle)
{
    ViewCamera result;
    fvo::FvoCamera& c = result.camera;
    const double width = settings.width, height = settings.height;
    const double sceneWidth = std::max(1e-6, double(scene.sceneWidth));
    const double sceneDepth = std::max(1e-6, double(scene.sceneDepth));
    const D3 toSensor = directionFromAngles(viewAngle[0], viewAngle[1]);
    const D3 forward = -1.0 * toSensor;
    D3 right{}, up{};
    cameraBasis(forward, settings.perspective, right, up);
    const D3 position{settings.sensorWorld[0] - sceneWidth / 2.0, std::max(0.01, double(settings.sensorWorld[2])),
                      settings.sensorWorld[1] - sceneDepth / 2.0};
    const double tanHalf = std::tan(double(settings.fov) * 0.5 * kPi / 180.0);
    c.toSensor = toFloat(toSensor);
    c.forward = toFloat(forward);
    c.right = toFloat(right);
    c.up = toFloat(up);
    c.position = toFloat(position);
    c.tanHalfFov = static_cast<float>(tanHalf);
    c.halfWidth = static_cast<float>(tanHalf * width / height);
    c.width = settings.width;
    c.height = settings.height;
    c.perspective = settings.perspective ? 1 : 0;
    // 平行投影像面：场景地面四角在像面基上的投影包络，按宽高比补足并外扩半个像元（Geometry::createSensor 同约定）。
    double minX = -1, maxX = 1, minY = -1, maxY = 1;
    if (!settings.perspective) {
        minX = minY = std::numeric_limits<double>::infinity();
        maxX = maxY = -std::numeric_limits<double>::infinity();
        for (const D3 corner : {D3{-sceneWidth / 2, 0, -sceneDepth / 2}, D3{-sceneWidth / 2, 0, sceneDepth / 2},
                                D3{sceneWidth / 2, 0, -sceneDepth / 2}, D3{sceneWidth / 2, 0, sceneDepth / 2}}) {
            const double x = dot(corner, right), y = dot(corner, up);
            minX = std::min(minX, x); maxX = std::max(maxX, x);
            minY = std::min(minY, y); maxY = std::max(maxY, y);
        }
    }
    double rangeX = std::max(1e-6, maxX - minX), rangeY = std::max(1e-6, maxY - minY);
    const double centerX = (minX + maxX) / 2, centerY = (minY + maxY) / 2;
    const double aspect = width / height;
    if (rangeX / rangeY > aspect) rangeY = rangeX / aspect;
    else rangeX = rangeY * aspect;
    rangeX *= 1.0 + 0.5 / width;
    rangeY *= 1.0 + 0.5 / height;
    c.viewMinX = static_cast<float>(centerX - rangeX / 2);
    c.viewMaxY = static_cast<float>(centerY + rangeY / 2);
    c.viewRangeX = static_cast<float>(rangeX);
    c.viewRangeY = static_cast<float>(rangeY);
    // 正射（天底）输出网格：东西/南北范围按宽高比补足；格点按 width-1 / height-1 等分（与原 JS 相同）。
    double east = sceneDepth, north = sceneWidth;
    if (east / north > aspect) north = east / aspect;
    else east = north * aspect;
    c.orthMinZ = static_cast<float>(-east / 2);
    c.orthMaxX = static_cast<float>(north / 2);
    c.orthRangeEast = static_cast<float>(east);
    c.orthRangeNorth = static_cast<float>(north);
    c.sceneHalfWidth = static_cast<float>(sceneWidth / 2);
    c.sceneHalfDepth = static_cast<float>(sceneDepth / 2);
    c.rasterWidth = static_cast<float>(std::max(1, settings.width - 1));
    c.rasterHeight = static_cast<float>(std::max(1, settings.height - 1));
    c.rayFar = 2.0f * scene.boundingRadius + 10.0f;
    // 文件名用的视角：透视投影由相机方向反算（天顶几乎垂直时方位取 0）。
    if (settings.perspective) {
        const double horizontal = std::hypot(toSensor.x, toSensor.z);
        result.namingVza = static_cast<float>(std::acos(std::clamp(toSensor.y, -1.0, 1.0)) * 180.0 / kPi);
        result.namingVaa = horizontal < 1e-9 ? 0.0f
            : static_cast<float>(std::fmod(std::atan2(toSensor.z, toSensor.x) * 180.0 / kPi + 360.0, 360.0));
    } else {
        result.namingVza = viewAngle[0];
        result.namingVaa = viewAngle[1];
    }
    return result;
}

// RenderInput.params 布局（facet_image.glsl loadCamera 与 main 读取顺序相同）。
std::array<float, 40> packParams(const fvo::FvoCamera& c, const vec3& sun, float shadowEps, float windSpeed)
{
    std::array<float, 40> p{};
    const auto put3 = [&](size_t at, const vec3& v) { p[at] = v.x; p[at + 1] = v.y; p[at + 2] = v.z; };
    put3(0, c.toSensor); put3(3, c.forward); put3(6, c.right); put3(9, c.up); put3(12, c.position);
    p[15] = c.viewMinX; p[16] = c.viewMaxY; p[17] = c.viewRangeX; p[18] = c.viewRangeY;
    p[19] = c.tanHalfFov; p[20] = c.halfWidth;
    p[21] = c.orthMaxX; p[22] = c.orthMinZ; p[23] = c.orthRangeNorth; p[24] = c.orthRangeEast;
    p[25] = c.sceneHalfWidth; p[26] = c.sceneHalfDepth; p[27] = c.rasterWidth; p[28] = c.rasterHeight;
    p[29] = c.rayFar; p[30] = c.perspective ? 1.0f : 0.0f;
    put3(31, sun); p[34] = shadowEps; p[35] = windSpeed;
    return p;
}

} // namespace

// ---------------------------------------------------------------- CPU 渲染器
struct CpuRenderer::Impl {
    const SceneData* scene{nullptr};
    std::unique_ptr<histream::raytracing::TriangleBvh> bvh;
};

// 引用场景并为 CPU 成像建立三角形求交结构，场景需比渲染器存活更久。
CpuRenderer::CpuRenderer(const SceneData& scene) : m_impl(std::make_unique<Impl>())
{
    m_impl->scene = &scene;
    std::vector<std::vector<histream::raytracing::Triangle>> meshes(1);
    meshes[0].resize(scene.facetCount);
    const auto& vertices = *scene.vertices;
    for (uint32_t facet = 0; facet < scene.facetCount; ++facet)
        for (int k = 0; k < 3; ++k) {
            const auto& v = vertices[size_t(facet) * 3U + size_t(k)];
            meshes[0][facet].vertices[size_t(k)] = {v.position[0], v.position[1], v.position[2]};
        }
    std::vector<histream::raytracing::Instance> instances(1);
    m_impl->bvh = std::make_unique<histream::raytracing::TriangleBvh>(std::move(meshes), std::move(instances));
}

CpuRenderer::~CpuRenderer() = default;

// 按像素发射观测射线，求光学或热红外波段的成像结果。
std::vector<float> CpuRenderer::render(const RenderInput& input) const
{
    const SceneData& scene = *m_impl->scene;
    const Request& request = *input.request;
    const fvo::FvoCamera& camera = input.camera;
    const size_t pixels = size_t(camera.width) * size_t(camera.height);
    const size_t bands = request.bandCount;
    std::vector<float> output(pixels * bands, std::numeric_limits<float>::quiet_NaN());
    const auto& vertices = *scene.vertices;
    const vec3 sun{input.params[31], input.params[32], input.params[33]};
    const bool special = !scene.surfaceSlot.empty() && !scene.surfaces.empty() && input.materialStride > 0;
    const auto position = [&](size_t index) {
        const auto& v = vertices[index];
        return vec3{v.position[0], v.position[1], v.position[2]};
    };
    const auto& bvh = *m_impl->bvh;
    const auto renderRows = [&](size_t beginRow, size_t endRow) {
        for (size_t y = beginRow; y < endRow; ++y)
            for (int x = 0; x < camera.width; ++x) {
                vec3 origin{}, direction{};
                if (!fvo::fvoOutputRay(camera, x, int(y), origin, direction)) continue;
                histream::raytracing::Ray ray;
                ray.origin = {origin.x, origin.y, origin.z};
                ray.direction = {direction.x, direction.y, direction.z};
                ray.minimum = 0.0;
                ray.maximum = 2.0 * camera.rayFar + 1.0e6;
                const auto hit = bvh.closestHit(ray);
                if (!hit) continue;
                const uint32_t facet = static_cast<uint32_t>(hit->triangle);
                const vec3 a = position(size_t(facet) * 3U), b = position(size_t(facet) * 3U + 1U),
                           c = position(size_t(facet) * 3U + 2U);
                const vec3 geometric = fvo::cross(b - a, c - a);
                const vec3 center = (1.0f / 3.0f) * (a + b + c);
                const int side = fvo::fvoObservedSide(camera, geometric, center);
                const vec3 hitPoint = origin + static_cast<float>(hit->distance) * direction;
                const vec3 n = fvo::normalize(geometric);
                bool lit = false;
                if (input.sunUp) {
                    const vec3 toward = fvo::dot(n, sun) >= 0.0f ? n : -n;
                    const vec3 start = hitPoint + input.shadowEps * toward;
                    histream::raytracing::Ray shadow;
                    shadow.origin = {start.x, start.y, start.z};
                    shadow.direction = {sun.x, sun.y, sun.z};
                    shadow.minimum = input.shadowEps;
                    shadow.maximum = 1.0e7;
                    lit = !bvh.occluded(shadow);
                }
                const size_t pixel = y * size_t(camera.width) + size_t(x);
                const size_t stateBase = size_t(facet) * 4U + size_t(side) * 2U + (lit ? 0U : 1U);
                const int slot = special ? scene.surfaceSlot[facet] : -1;
                const vec3 sideNormal = side == 0 ? n : -n;
                const vec3 view = -direction;
                for (size_t band = 0; band < bands; ++band) {
                    float value = request.states[band * size_t(scene.facetCount) * 4U + stateBase];
                    if (slot >= 0) {
                        const float* m = input.materialTable.data() + size_t(slot) * input.materialStride;
                        const bool thermal = input.bandTable[band * 4U + 1U] > 0.5f;
                        const float wavelength = input.bandTable[band * 4U];
                        const float beam = input.bandTable[band * 4U + 2U];
                        const float* temperature = request.sideTemperature.empty() ? nullptr
                            : request.sideTemperature.data() + size_t(facet) * 4U + size_t(side) * 2U;
                        const float bbLit = thermal && temperature ? fvo::fvoPlanck(wavelength, temperature[0]) : 0.0f;
                        const float bbShaded = thermal && temperature ? fvo::fvoPlanck(wavelength, temperature[1]) : 0.0f;
                        const float rawReflectance = m[4 + band] * (thermal ? 1.0f : scene.textureFactor[facet]);
                        const float transmittance = m[4 + bands + band];
                        if (m[0] == kSurfaceWater) {
                            value = fvo::fvoWaterImageValue(value, lit, rawReflectance, transmittance, m[1],
                                fvo::fvoWaterSlopeVariance(m[2], input.params[35]), m[3],
                                sideNormal, sun, view, beam, bbLit, bbShaded);
                        } else if (m[0] == kSurfaceHapke) {
                            // 光学 base = 反射率（已乘纹理，限幅 0..1）；热红外 base = 1 − r − τ（与求解相同）。
                            const float r = fvo::clamp(rawReflectance, 0.0f, 1.0f);
                            const float tau = fvo::clamp(transmittance, 0.0f, 1.0f - r);
                            const float base = thermal ? fvo::max(0.0f, 1.0f - r - tau) : r;
                            const HapkeSamples h = sampleHapke(scene.hapkeTable, fvo::clamp(r, 0.0f, 0.999f),
                                fvo::fvoHapkeViewMu(n, view), fvo::fvoHapkeViewMu(n, vec3{0.0f, 1.0f, 0.0f}), base);
                            value = fvo::fvoHapkeImageValue(value, lit, thermal, base, tau, m[1], n, sideNormal, sun,
                                view, beam, bbLit, bbShaded, h.bihemispherical, h.directionalView,
                                h.directionalZenith, h.thermal);
                        }
                    }
                    output[band * pixels + pixel] = value;
                }
            }
    };
    histream::cpu::parallelRanges(size_t(camera.height), 4, std::max(1, omp_get_max_threads()), renderRows);
    return output;
}

// 沿相机射线求被动微波亮温，使用面元材质与大气信息。
std::vector<float> CpuRenderer::renderMicrowave(const RenderInput& input, const histream::mw3d::Config& mw) const
{
    const SceneData& scene = *m_impl->scene;
    const Request& request = *input.request;
    const fvo::FvoCamera& camera = input.camera;
    const size_t pixels = size_t(camera.width) * size_t(camera.height);
    const size_t nb = mw.bands.size();
    const size_t outBands = nb * 2U;
    std::vector<float> output(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
    if (nb == 0 || scene.microwaveSlot.size() < scene.facetCount || scene.microwaveMaterials.empty())
        return output;

    const auto& vertices = *scene.vertices;
    const auto& bvh = *m_impl->bvh;
    const vec3 sun{input.params[31], input.params[32], input.params[33]};
    const bool hasTemp = request.sideTemperature.size() >= size_t(scene.facetCount) * 4U;
    const double rayMax = 2.0 * double(camera.rayFar) + 1.0e6;
    const int maxLeafHits = std::clamp(mw.maxLeafHits, 1, 256);
    std::vector<double> freqs;
    for (const auto& b : mw.bands) freqs.push_back(b.frequencyGHz);
    const auto atm = stream::buildMicrowaveAtmosphere(mw.atmosphere, freqs);
    const auto sky = [&](size_t b, float upY) { return histream::mw3d::skyBrightnessAlong(atm, b, mw.skyBrightnessK, upY); };

    const auto position = [&](size_t index) {
        const auto& v = vertices[index];
        return vec3{v.position[0], v.position[1], v.position[2]};
    };
    const auto facetTempK = [&](uint32_t facet, int side, const vec3& hitPoint, const vec3& n) -> double {
        if (!hasTemp) return 295.0;
        const float tLit = request.sideTemperature[size_t(facet) * 4U + size_t(side) * 2U];
        const float tShd = request.sideTemperature[size_t(facet) * 4U + size_t(side) * 2U + 1U];
        const bool okLit = std::isfinite(tLit) && tLit >= 100.0f && tLit <= 450.0f;
        const bool okShd = std::isfinite(tShd) && tShd >= 100.0f && tShd <= 450.0f;
        if (okLit && okShd) {
            bool lit = false;
            if (input.sunUp) {
                const vec3 toward = fvo::dot(n, sun) >= 0.0f ? n : -n;
                const vec3 start = hitPoint + input.shadowEps * toward;
                histream::raytracing::Ray shadow;
                shadow.origin = {start.x, start.y, start.z};
                shadow.direction = {sun.x, sun.y, sun.z};
                shadow.minimum = input.shadowEps;
                shadow.maximum = 1.0e7;
                lit = !bvh.occluded(shadow);
            }
            return lit ? double(tLit) : double(tShd);
        }
        if (okLit) return double(tLit);
        if (okShd) return double(tShd);
        return 295.0;
    };

    const auto tracePath = [&](const vec3& orig, const vec3& dir,
                               std::vector<double>& gamma, std::vector<double>& tbUp,
                               std::vector<double>& cumNadirVwc,
                               bool& hitOpaque, uint32_t& opaqueFacet, vec3& opaquePoint, vec3& opaqueNormal,
                               int& opaqueSide, bool& touchedAny) {
        gamma.assign(nb, 1.0);
        tbUp.assign(nb, 0.0);
        cumNadirVwc.assign(nb, 0.0);
        hitOpaque = false;
        touchedAny = false;
        const double muEff = std::max(std::abs(double(dir.y)), 0.05);
        histream::raytracing::Ray ray;
        ray.origin = {orig.x, orig.y, orig.z};
        ray.direction = {dir.x, dir.y, dir.z};
        ray.minimum = 1.0e-4;
        ray.maximum = rayMax;

        for (int step = 0; step < maxLeafHits; ++step) {
            const auto hit = bvh.closestHit(ray);
            if (!hit) break;
            const uint32_t facet = static_cast<uint32_t>(hit->triangle);
            const int32_t slot = scene.microwaveSlot[facet];
            if (slot < 0 || size_t(slot) >= scene.microwaveMaterials.size()) {
                ray.minimum = hit->distance + 1.0e-4;
                continue;
            }
            const auto& mat = scene.microwaveMaterials[size_t(slot)];
            const vec3 a = position(size_t(facet) * 3U), b = position(size_t(facet) * 3U + 1U),
                       c = position(size_t(facet) * 3U + 2U);
            const vec3 geometric = fvo::cross(b - a, c - a);
            const vec3 n = fvo::normalize(geometric);
            const vec3 hp = orig + static_cast<float>(hit->distance) * dir;
            const int side = fvo::dot(geometric, -dir) >= 0.0f ? 0 : 1;
            touchedAny = true;

            if (mat.kind == histream::mw3d::SurfaceKind::Vegetation) {
                // 单叶片相对微波波长极薄：按半透明 τ–ω 介质处理，按 1/|n·d| 投影保持任意叶倾角分布下
                // 期望光深严格等于 b·LAI·vwcPerLai / cosθ。
                const double absCos = std::max(std::abs(double(fvo::dot(n, dir))), 0.15);
                const double tv = facetTempK(facet, side, hp, n);
                for (size_t band = 0; band < nb; ++band) {
                    const auto& mb = mw.bands[band];
                    const double pathVwc = mb.vwcPerLai / absCos;
                    const double rawNadir = pathVwc * muEff;
                    const double room = std::max(0.0, mb.maxVwc - cumNadirVwc[band]);
                    const double usedNadir = std::min(rawNadir, room);
                    cumNadirVwc[band] += usedNadir;
                    const double dTau = mb.bFactor * (usedNadir / muEff);
                    if (dTau <= 0.0) continue;
                    const double gLeaf = std::exp(-dTau);
                    tbUp[band] += gamma[band] * (1.0 - mb.omega) * (1.0 - gLeaf) * tv;
                    gamma[band] *= gLeaf;
                }
                ray.minimum = hit->distance + 1.0e-4;
                continue;
            }
            hitOpaque = true;
            opaqueFacet = facet;
            opaquePoint = hp;
            opaqueNormal = fvo::dot(n, -dir) >= 0.0f ? n : -n;
            opaqueSide = side;
            break;
        }
    };

    const auto renderRows = [&](size_t beginRow, size_t endRow) {
        std::vector<double> gamma, tbUp, cumVwc;
        std::vector<double> sGamma, sTbUp, sCumVwc;
        for (size_t y = beginRow; y < endRow; ++y) {
            for (int x = 0; x < camera.width; ++x) {
                vec3 origin{}, direction{};
                if (!fvo::fvoOutputRay(camera, x, int(y), origin, direction)) continue;
                direction = fvo::normalize(direction);

                bool hitOpaque = false, touchedAny = false;
                uint32_t opaqueFacet = 0;
                vec3 opaquePoint{}, opaqueNormal{};
                int opaqueSide = 0;
                tracePath(origin, direction, gamma, tbUp, cumVwc,
                          hitOpaque, opaqueFacet, opaquePoint, opaqueNormal, opaqueSide, touchedAny);
                if (!touchedAny) continue;

                const size_t pixel = y * size_t(camera.width) + size_t(x);
                // 大气顶：T_up + Γ·T_B,toc（大气未启用时恒等）。
                const double viewZen = histream::mw3d::viewZenithFromRay(direction.y);
                const auto toa = [&](size_t b, double tb) {
                    if (atm.empty()) return tb;
                    const auto a = atm[b].at(viewZen);
                    return a.upwellingK + a.transmittance * tb;
                };
                if (!hitOpaque) {
                    for (size_t b = 0; b < nb; ++b) {
                        const float tb = static_cast<float>(toa(b, tbUp[b] + gamma[b] * sky(b, direction.y)));
                        output[(2 * b) * pixels + pixel] = tb;
                        output[(2 * b + 1) * pixels + pixel] = tb;
                    }
                    continue;
                }

                const auto& mat = scene.microwaveMaterials[size_t(scene.microwaveSlot[opaqueFacet])];
                const vec3 viewToSensor = -direction;
                const double cosLoc = std::clamp(double(fvo::dot(opaqueNormal, viewToSensor)), 0.0, 1.0);
                const double localIncDeg = std::acos(cosLoc) * (180.0 / kPi);
                const double ts = facetTempK(opaqueFacet, opaqueSide, opaquePoint, opaqueNormal);

                // 二次镜面反射：积分沿反射方向的植被下行发射 + 相邻面元二次发射 + 天空背景。
                const vec3 reflDir = fvo::normalize(direction - (2.0f * fvo::dot(direction, opaqueNormal)) * opaqueNormal);
                const vec3 reflOrigin = opaquePoint + 1.0e-3f * opaqueNormal;
                bool secOpaque = false, secTouched = false;
                uint32_t secFacet = 0;
                vec3 secPoint{}, secNormal{};
                int secSide = 0;
                tracePath(reflOrigin, reflDir, sGamma, sTbUp, sCumVwc,
                          secOpaque, secFacet, secPoint, secNormal, secSide, secTouched);
                double secIncDeg = 0.0, secTs = 295.0;
                MicrowaveFacetMaterial secMat{};
                if (secOpaque) {
                    secMat = scene.microwaveMaterials[size_t(scene.microwaveSlot[secFacet])];
                    const double c2 = std::clamp(double(fvo::dot(secNormal, -reflDir)), 0.0, 1.0);
                    secIncDeg = std::acos(c2) * (180.0 / kPi);
                    secTs = facetTempK(secFacet, secSide, secPoint, secNormal);
                }

                const std::array<double, 3> viewArr{viewToSensor.x, viewToSensor.y, viewToSensor.z};
                const std::array<double, 3> normArr{opaqueNormal.x, opaqueNormal.y, opaqueNormal.z};
                for (size_t b = 0; b < nb; ++b) {
                    const auto& mb = mw.bands[b];
                    const auto surf = histream::mw3d::evaluateOpaqueSurface(
                        mat.kind, mb, mw, localIncDeg, ts, double(mat.soilMoisture));
                    if (!surf.ok) continue;

                    double tbDownH = sTbUp[b] + sGamma[b] * sky(b, reflDir.y);
                    double tbDownV = tbDownH;
                    if (secOpaque) {
                        const auto surf2 = histream::mw3d::evaluateOpaqueSurface(
                            secMat.kind, mb, mw, secIncDeg, secTs, double(secMat.soilMoisture));
                        if (surf2.ok) {
                            const vec3 refl2 = fvo::normalize(reflDir - (2.0f * fvo::dot(reflDir, secNormal)) * secNormal);
                            const double sky2 = sky(b, refl2.y);
                            const double e2h = surf2.eh * secTs + surf2.rh * sky2;
                            const double e2v = surf2.ev * secTs + surf2.rv * sky2;
                            const std::array<double, 3> v2{-reflDir.x, -reflDir.y, -reflDir.z};
                            const std::array<double, 3> n2{secNormal.x, secNormal.y, secNormal.z};
                            const auto rot2 = stream::microwaveRotatePolarization(e2h, e2v, v2, n2, normArr);
                            tbDownH = sTbUp[b] + sGamma[b] * rot2[0];
                            tbDownV = sTbUp[b] + sGamma[b] * rot2[1];
                        }
                    }

                    const double tbSurfLocH = surf.eh * ts + surf.rh * tbDownH;
                    const double tbSurfLocV = surf.ev * ts + surf.rv * tbDownV;
                    const auto tbSurfGlob = stream::microwaveRotatePolarization(tbSurfLocH, tbSurfLocV, viewArr, normArr);

                    output[(2 * b) * pixels + pixel] = static_cast<float>(toa(b, tbUp[b] + gamma[b] * tbSurfGlob[0]));
                    output[(2 * b + 1) * pixels + pixel] = static_cast<float>(toa(b, tbUp[b] + gamma[b] * tbSurfGlob[1]));
                }
            }
        }
    };
    histream::cpu::parallelRanges(size_t(camera.height), 4, std::max(1, omp_get_max_threads()), renderRows);
    return output;
}

// 沿观测方向计算主动雷达各极化的后向散射。
std::vector<float> CpuRenderer::renderRadar(const RenderInput& input, const histream::mw3d::RadarConfig& rd) const
{
    const SceneData& scene = *m_impl->scene;
    const Request& request = *input.request;
    const fvo::FvoCamera& camera = input.camera;
    const size_t pixels = size_t(camera.width) * size_t(camera.height);
    const size_t nb = rd.bands.size();
    const size_t outBands = nb * 3U;
    std::vector<float> output(pixels * outBands, std::numeric_limits<float>::quiet_NaN());
    if (nb == 0 || scene.microwaveSlot.size() < scene.facetCount || scene.microwaveMaterials.empty())
        return output;

    const auto& vertices = *scene.vertices;
    const auto& bvh = *m_impl->bvh;
    const bool hasTemp = request.sideTemperature.size() >= size_t(scene.facetCount) * 4U;
    const double rayMax = 2.0 * double(camera.rayFar) + 1.0e6;
    const int maxLeafHits = std::clamp(rd.maxLeafHits, 1, 256);
    std::vector<double> sarFreqs;
    for (const auto& b : rd.bands) sarFreqs.push_back(b.frequencyGHz);
    const auto sarAtm = stream::buildMicrowaveAtmosphere(rd.atmosphere, sarFreqs);

    const auto position = [&](size_t index) {
        const auto& v = vertices[index];
        return vec3{v.position[0], v.position[1], v.position[2]};
    };
    // 主动微波只在水体介电（Klein & Swift）中用到表面温度：取受光/阴影均值，不追阴影射线。
    const auto facetTempK = [&](uint32_t facet, int side) -> double {
        if (!hasTemp) return 293.15;
        const float tLit = request.sideTemperature[size_t(facet) * 4U + size_t(side) * 2U];
        const float tShd = request.sideTemperature[size_t(facet) * 4U + size_t(side) * 2U + 1U];
        const bool okLit = std::isfinite(tLit) && tLit >= 250.0f && tLit <= 350.0f;
        const bool okShd = std::isfinite(tShd) && tShd >= 250.0f && tShd <= 350.0f;
        if (okLit && okShd) return 0.5 * (double(tLit) + double(tShd));
        if (okLit) return double(tLit);
        if (okShd) return double(tShd);
        return 293.15;
    };

    struct PathState {
        std::vector<double> tau2, vegCo, vegCross, cumNadirVwc;
        bool hitOpaque{false}, touchedAny{false};
        uint32_t facet{0};
        vec3 point{}, normal{};
        int side{0};
    };
    // 沿射线穿透半透明叶片（WCM：每片叶按 1/|n·d| 投影的 VWC 光深，与体元/像元同一 A、B、VWC 限幅），
    // 直到命中第一个不透明面元。accumulateVolume=false 时只累计衰减（二面角二次射线）。
    const auto tracePath = [&](const vec3& orig, const vec3& dir, bool accumulateVolume, PathState& st) {
        st.tau2.assign(nb, 1.0);
        st.vegCo.assign(nb, 0.0);
        st.vegCross.assign(nb, 0.0);
        st.cumNadirVwc.assign(nb, 0.0);
        st.hitOpaque = false;
        st.touchedAny = false;
        const double muEff = std::max(std::abs(double(dir.y)), 0.05);
        histream::raytracing::Ray ray;
        ray.origin = {orig.x, orig.y, orig.z};
        ray.direction = {dir.x, dir.y, dir.z};
        ray.minimum = 1.0e-4;
        ray.maximum = rayMax;
        for (int step = 0; step < maxLeafHits; ++step) {
            const auto hit = bvh.closestHit(ray);
            if (!hit) break;
            const uint32_t facet = static_cast<uint32_t>(hit->triangle);
            const int32_t slot = scene.microwaveSlot[facet];
            if (slot < 0 || size_t(slot) >= scene.microwaveMaterials.size()) {
                ray.minimum = hit->distance + 1.0e-4;
                continue;
            }
            const auto& mat = scene.microwaveMaterials[size_t(slot)];
            const vec3 a = position(size_t(facet) * 3U), b = position(size_t(facet) * 3U + 1U),
                       c = position(size_t(facet) * 3U + 2U);
            const vec3 geometric = fvo::cross(b - a, c - a);
            const vec3 n = fvo::normalize(geometric);
            st.touchedAny = true;
            if (mat.kind == histream::mw3d::SurfaceKind::Vegetation) {
                const double absCos = std::max(std::abs(double(fvo::dot(n, dir))), 0.15);
                for (size_t band = 0; band < nb; ++band) {
                    const auto& rb = rd.bands[band];
                    const double rawNadir = (rb.vwcPerLai / absCos) * muEff;
                    const double room = std::max(0.0, rb.maxVwc - st.cumNadirVwc[band]);
                    const double usedNadir = std::min(rawNadir, room);
                    if (!(usedNadir > 0.0)) continue;
                    st.cumNadirVwc[band] += usedNadir;
                    const double segTau2 = std::exp(-2.0 * rb.wcmB * (usedNadir / muEff));
                    if (accumulateVolume) {
                        const double weight = st.tau2[band] * muEff * (1.0 - segTau2);
                        st.vegCo[band] += weight * rb.wcmACo;
                        st.vegCross[band] += weight * rb.wcmACross;
                    }
                    st.tau2[band] *= segTau2;
                }
                ray.minimum = hit->distance + 1.0e-4;
                continue;
            }
            st.hitOpaque = true;
            st.facet = facet;
            st.point = orig + static_cast<float>(hit->distance) * dir;
            st.normal = fvo::dot(n, -dir) >= 0.0f ? n : -n;
            st.side = fvo::dot(geometric, -dir) >= 0.0f ? 0 : 1;
            break;
        }
    };

    const auto renderRows = [&](size_t beginRow, size_t endRow) {
        PathState primary, secondary;
        std::vector<double> lin(outBands);
        for (size_t y = beginRow; y < endRow; ++y) {
            for (int x = 0; x < camera.width; ++x) {
                vec3 origin{}, direction{};
                if (!fvo::fvoOutputRay(camera, x, int(y), origin, direction)) continue;
                direction = fvo::normalize(direction);
                tracePath(origin, direction, true, primary);
                if (!primary.touchedAny) continue;
                const size_t pixel = y * size_t(camera.width) + size_t(x);
                std::fill(lin.begin(), lin.end(), std::numeric_limits<double>::quiet_NaN());

                if (!primary.hitOpaque) {
                    for (size_t b = 0; b < nb; ++b) {
                        lin[3 * b] = primary.vegCo[b];
                        lin[3 * b + 1] = primary.vegCross[b];
                        lin[3 * b + 2] = primary.vegCo[b];
                    }
                } else {
                    const auto& mat = scene.microwaveMaterials[size_t(scene.microwaveSlot[primary.facet])];
                    const vec3 viewToRadar = -direction;
                    const double cosLoc = std::clamp(double(fvo::dot(primary.normal, viewToRadar)), 0.0, 1.0);
                    const double localIncDeg = std::acos(cosLoc) * (180.0 / kPi);
                    const double ts = facetTempK(primary.facet, primary.side);

                    // 二面角（Double-Bounce）：沿镜面方向追二次射线，若命中的第二面再反射后回到雷达方向则计入强回波。
                    const vec3 reflDir = fvo::normalize(direction - (2.0f * fvo::dot(direction, primary.normal)) * primary.normal);
                    const vec3 reflOrigin = primary.point + 1.0e-3f * primary.normal;
                    bool hasDihedral = false;
                    double secIncDeg = 0.0, secTs = 293.15, dihedralWeight = 0.0;
                    MicrowaveFacetMaterial secMat{};
                    if (rd.dihedralGain > 0.0) {
                        tracePath(reflOrigin, reflDir, false, secondary);
                        if (secondary.hitOpaque) {
                            secMat = scene.microwaveMaterials[size_t(scene.microwaveSlot[secondary.facet])];
                            const double c2 = std::clamp(double(fvo::dot(secondary.normal, -reflDir)), 0.0, 1.0);
                            secIncDeg = std::acos(c2) * (180.0 / kPi);
                            const vec3 refl2 = fvo::normalize(reflDir - (2.0f * fvo::dot(reflDir, secondary.normal)) * secondary.normal);
                            const double muRetro = double(fvo::dot(refl2, viewToRadar));
                            dihedralWeight = histream::mw3d::radarDihedralWeight(muRetro, rd);
                            if (dihedralWeight > 0.0) {
                                hasDihedral = true;
                                secTs = facetTempK(secondary.facet, secondary.side);
                            }
                        }
                    }

                    const std::array<double, 3> viewArr{viewToRadar.x, viewToRadar.y, viewToRadar.z};
                    const std::array<double, 3> normArr{primary.normal.x, primary.normal.y, primary.normal.z};
                    for (size_t b = 0; b < nb; ++b) {
                        const auto& rb = rd.bands[b];
                        const auto surf = histream::mw3d::evaluateOpaqueRadarSurface(
                            mat.kind, rb, rd, localIncDeg, ts, double(mat.soilMoisture));
                        if (!surf.ok) continue;
                        double locVv = surf.vv, locVh = surf.vh, locHh = surf.hh;
                        if (hasDihedral) {
                            const auto r1 = histream::mw3d::evaluateOpaqueRadarReflectivity(
                                mat.kind, rb, rd, localIncDeg, ts, double(mat.soilMoisture));
                            const auto r2 = histream::mw3d::evaluateOpaqueRadarReflectivity(
                                secMat.kind, rb, rd, secIncDeg, secTs, double(secMat.soilMoisture));
                            const double w = secondary.tau2[b] * dihedralWeight;
                            const double dbHh = w * r1[0] * r2[0];
                            const double dbVv = w * r1[1] * r2[1];
                            locHh += dbHh;
                            locVv += dbVv;
                            locVh += stream::kRadarDihedralCrossRatio * 0.5 * (dbHh + dbVv);
                        }
                        const auto glob = stream::radarRotateBackscatter(locVv, locVh, locHh, viewArr, normArr);
                        lin[3 * b] = primary.vegCo[b] + primary.tau2[b] * glob[0];
                        lin[3 * b + 1] = primary.vegCross[b] + primary.tau2[b] * glob[1];
                        lin[3 * b + 2] = primary.vegCo[b] + primary.tau2[b] * glob[2];
                    }
                }

                for (size_t k = 0; k < outBands; ++k) {
                    if (!std::isfinite(lin[k])) continue;
                    double value = lin[k];
                    if (!sarAtm.empty()) {
                        const double t = sarAtm[k / 3U].at(histream::mw3d::viewZenithFromRay(direction.y)).transmittance;
                        value *= t * t;  // 双程大气衰减
                    }
                    if (rd.looks > 0) {
                        const std::uint64_t seed = (static_cast<std::uint64_t>(pixel) << 16U) ^
                                                   (static_cast<std::uint64_t>(k) * 0x9e3779b97f4a7c15ULL);
                        value *= stream::radarSpeckleFactor(rd.looks, seed);
                    }
                    output[k * pixels + pixel] = static_cast<float>(stream::radarLinearToDb(value));
                }
            }
        }
    };
    histream::cpu::parallelRanges(size_t(camera.height), 4, std::max(1, omp_get_max_threads()), renderRows);
    return output;
}

// ---------------------------------------------------------------- 调度与写出
Result writeImages(const Settings& settings, const SceneData& scene, const Request& request,
                   const std::string& outputDirectory, FileIO& io, const GpuRenderer& gpu, State& state)
{
    Result result;
    if (!settings.enabled || request.states == nullptr || request.bandCount == 0) return result;
    const size_t bands = request.bandCount;
    if (!settings.temperatureOutput && bands != settings.wavelengths.size())
        throw std::runtime_error("facet image: band count differs from the solved wavelengths");
    // 波段表：波长（nm）、热红外标志、beam；温度输出只有 1 个波段（热红外输出波长）。
    std::vector<float> bandTable(bands * 4U, 0.0f);
    for (size_t band = 0; band < bands; ++band) {
        const float wavelength = settings.temperatureOutput ? settings.thermalOutputWavelength : settings.wavelengths[band];
        bandTable[band * 4U] = nanometers(wavelength);
        bandTable[band * 4U + 1U] = band < request.bandThermal.size() ? float(request.bandThermal[band])
                                                                        : float(!isOpticalWavelength(wavelength));
        bandTable[band * 4U + 2U] = band < request.beam.size() ? request.beam[band] : 0.0f;
    }
    // 方向性表面表（温度输出不做换算）：kind 码、参数（水面：折射率、斜率方差、漫反射份额；Hapke：强度）、ρ[b]、τ[b]。
    std::vector<float> materialTable;
    uint32_t materialStride = 0;
    if (!settings.temperatureOutput && !scene.surfaces.empty() && !scene.surfaceSlot.empty()) {
        materialStride = static_cast<uint32_t>(4U + 2U * bands);
        materialTable.assign(scene.surfaces.size() * materialStride, 0.0f);
        for (size_t slot = 0; slot < scene.surfaces.size(); ++slot) {
            const SurfaceModel& w = scene.surfaces[slot];
            float* m = materialTable.data() + slot * materialStride;
            if (w.kind == 2) {
                m[0] = kSurfaceHapke;
                m[1] = w.strength;
            } else {
                m[0] = w.brdfModel == 1 ? kSurfaceWater : kSurfaceLambert;
                m[1] = w.refractiveIndex;
                m[2] = w.slopeVariance;
                m[3] = w.diffuseFraction;
            }
            for (size_t band = 0; band < bands; ++band) {
                m[4 + band] = band < w.reflectance.size() ? w.reflectance[band] : 0.0f;
                m[4 + bands + band] = band < w.transmittance.size() ? w.transmittance[band] : 0.0f;
            }
        }
    }
    const D3 sunDouble = directionFromAngles(request.sunZenith, request.sunAzimuth);
    const vec3 sun = toFloat(sunDouble);
    const bool sunUp = sunDouble.y > 1e-4;
    const float shadowEps = std::max(1.0e-5f * scene.boundingRadius, 1.0e-5f);
    const std::vector<std::string> bandNames = [&]() {
        std::vector<std::string> names;
        if (settings.temperatureOutput) { names.push_back("\xE6\xB8\xA9\xE5\xBA\xA6 [K]"); return names; }
        for (const float wavelength : settings.wavelengths)
            names.push_back((isOpticalWavelength(wavelength) ? "Reflectance [-] @ " : "Spectral radiance [W m-2 sr-1 um-1] @ ")
                            + numberText(wavelength) + " nm");
        return names;
    }();
    const std::string suffix = std::string("_f") + (settings.atmosphere.enabled ? "_a" : "");
    const float sensorAltitude = std::max(0.0f, settings.sensorWorld[2]);
    bool usedGpu = false, usedCpu = false;
    for (const auto& viewAngle : settings.viewAngles) {
        const ViewCamera view = makeCamera(settings, scene, viewAngle);
        RenderInput input;
        input.scene = &scene;
        input.request = &request;
        input.camera = view.camera;
        input.params = packParams(view.camera, sun, shadowEps, request.windSpeed);
        input.bandTable = bandTable;
        input.materialTable = materialTable;
        input.materialStride = materialStride;
        input.sunUp = sunUp;
        input.temperatureOutput = settings.temperatureOutput;
        input.shadowEps = shadowEps;
        std::vector<float> image;
        if (gpu && !state.gpuDisabled) {
            try {
                image = gpu(input);
                usedGpu = true;
            } catch (const std::exception& error) {
                state.gpuDisabled = true;
                state.gpuFailure = error.what();
                result.warnings.push_back(std::string("GPU facet imaging failed (") + error.what() +
                                          "); the remaining images use the CPU renderer");
                std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
            }
        }
        if (image.empty()) {
            if (!state.cpu) state.cpu = std::make_unique<CpuRenderer>(scene);
            image = state.cpu->render(input);
            usedCpu = true;
        }
        const size_t pixels = size_t(settings.width) * size_t(settings.height);
        if (image.size() != pixels * bands) throw std::runtime_error("facet image: renderer returned a wrong size");
        // 天空像元（透视投影、无命中、视线朝上）与大气校正：主机上，用 atmosphere_lut.h（体元引擎同一实现）。
        for (size_t band = 0; band < bands; ++band) {
            const float wavelength = bandTable[band * 4U];
            const AtmosphereCorrection correction = settings.atmosphere.enabled
                ? sampleAtmosphereLut(settings.atmosphere, wavelength, sensorAltitude / 1000.0f, view.namingVza)
                : AtmosphereCorrection{};
            float* values = image.data() + band * pixels;
            for (int y = 0; y < settings.height; ++y)
                for (int x = 0; x < settings.width; ++x) {
                    float& value = values[size_t(y) * size_t(settings.width) + size_t(x)];
                    if (!std::isfinite(value)) {
                        float skyZenith = 0.0f;
                        if (settings.perspective && atmosphereSkyPixelZenith(x, y, settings.width, settings.height,
                                settings.fov, viewAngle[0], viewAngle[1], skyZenith))
                            value = atmosphereSkyOutputValue(settings.atmosphere, wavelength, sensorAltitude, skyZenith,
                                settings.temperatureOutput, request.skyTemperature, settings.skyAngularModel,
                                request.airTemperature);
                        continue;
                    }
                    if (settings.atmosphere.enabled)
                        value = atmosphereApplyCorrection(value, correction, wavelength, settings.temperatureOutput);
                }
        }
        Angle angle;
        angle.vza = view.namingVza;
        angle.vaa = view.namingVaa;
        angle.sza = request.time >= 0.0f ? request.sunZenith : settings.rtSunZenith;
        angle.saa = request.time >= 0.0f ? request.sunAzimuth : settings.rtSunAzimuth;
        if (!io.writeTIFData(outputDirectory, image.data(), settings.width, settings.height, static_cast<int>(bands),
                             angle, request.time, suffix, -1, false, bandNames)) {
            result.warnings.push_back("facet image could not be written for VZA " + numberText(angle.vza) +
                                      ", VAA " + numberText(angle.vaa));
            std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
            continue;
        }
        result.files.push_back(FileIO::observationTiffName(angle, request.time, suffix, -1));
        if (settings.microwave.enabled && !scene.microwaveMaterials.empty()) {
            try {
                if (!state.cpu) state.cpu = std::make_unique<CpuRenderer>(scene);
                const std::vector<float> mwImage = state.cpu->renderMicrowave(input, settings.microwave);
                const int mwBands = static_cast<int>(settings.microwave.bands.size() * 2U);
                const char* mwSuffix = settings.microwave.atmosphere.enabled ? "_f_mw_a" : "_f_mw";
                if (io.writeTIFData(outputDirectory, mwImage.data(), settings.width, settings.height, mwBands,
                                    angle, request.time, mwSuffix, -1, false,
                                    histream::mw3d::bandNames(settings.microwave.bands))) {
                    result.files.push_back(FileIO::observationTiffName(angle, request.time, mwSuffix, -1));
                } else {
                    result.warnings.push_back("facet microwave image could not be written for VZA " +
                                              numberText(angle.vza) + ", VAA " + numberText(angle.vaa));
                    std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
                }
            } catch (const std::exception& error) {
                result.warnings.push_back(std::string("facet microwave imaging failed: ") + error.what());
                std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
            }
        }
        if (settings.radar.enabled && !settings.radar.bands.empty() && !scene.microwaveMaterials.empty()) {
            try {
                if (!state.cpu) state.cpu = std::make_unique<CpuRenderer>(scene);
                const std::vector<float> sarImage = state.cpu->renderRadar(input, settings.radar);
                const int sarBands = static_cast<int>(settings.radar.bands.size() * 3U);
                const char* sarSuffix = settings.radar.atmosphere.enabled ? "_f_sar_a" : "_f_sar";
                if (io.writeTIFData(outputDirectory, sarImage.data(), settings.width, settings.height, sarBands,
                                    angle, request.time, sarSuffix, -1, false,
                                    histream::mw3d::radarBandNames(settings.radar.bands))) {
                    result.files.push_back(FileIO::observationTiffName(angle, request.time, sarSuffix, -1));
                } else {
                    result.warnings.push_back("facet radar (SAR) image could not be written for VZA " +
                                              numberText(angle.vza) + ", VAA " + numberText(angle.vaa));
                    std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
                }
            } catch (const std::exception& error) {
                result.warnings.push_back(std::string("facet radar (SAR) imaging failed: ") + error.what());
                std::cerr << "stream-engine: warning: " << result.warnings.back() << '\n';
            }
        }
    }
    result.backend = usedGpu && usedCpu ? "gpu+cpu" : usedGpu ? "gpu" : usedCpu ? "cpu" : "";
    return result;
}

} // namespace facetimage
