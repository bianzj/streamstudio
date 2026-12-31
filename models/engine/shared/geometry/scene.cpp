// ==========================================================================
// 文件：scene.cpp
// 功能：stream-engine 的场景构建——把工程中的背景、基元（树冠/建筑/水体等）和 OBJ 对象
//       转换为 RayTracing 的网格/实例，或 VoxelRT/VoxelEB 的体元（NanoVDB 索引 + VoxelLink）。
// 主要模块：
//   1. 匿名命名空间：DEM 高程场读取与插值（loadDemHeightField/demHeightAboveMinimum）、
//      DEM 体元地表网格（createVoxelDemBackground）、火焰/雾体元筛选（keepParticipatingMediumVoxel）
//   2. OBJ 体元化：三角形-体元裁剪求面积、SolidClosureIndex（建筑法向朝外）、voxelizeObjSurface
//   3. 绑定名称到 id 的辅助模板（requiredId/mappedId/requiredMappedId/idOrZero）
//      与 preparePrimitiveBuilding
//   4. 异质性体元（HEX）：实例旋转、世界体元累加、finalizeHexMixtures（描述符与混合材质）
//   5. createObjFilledVoxels：OBJ 实体 → 体元场景（逆映射填格、世界对齐代理网格）
//   6. Scene::createObjScene：RayTracing 模式的背景与 OBJ 网格/实例
//   7. Scene::createPrimObjScene 及 createPrimObj_Crown/Crowns/Building/Background：
//      VoxelEB（VoxelebIO）与 VoxelRT（VoxelrtIO）各一套基元体元化实现
//   8. Scene::XYZ2XZY（坐标轴重排）、Scene::outputObjMesh（导出 OBJ）
// 数据流：FileIO 解析出的场景配置（RaytracingXml/VoxelebXml 等）→ 本文件 → 各模式的 IO 对象
//   （meshio：网格与 MeshLink；instanceio：实例与 InstanceLink；voxelio：NanoVDB 句柄与 VoxelLink）
//   → 随后上传 GPU 供光线追踪/能量平衡使用。
// 与其他文件的关系：scene.h 声明 Scene；ObjLoader/VoxelDesigner 负责 OBJ 读取与基元三角化；
//   hexvoxel.h、hexneighbors.h、hexprojection.h 提供异质体元的投影与邻域相关量。
// 重要约定：体元/OBJ/Three.js 世界坐标为 +X 北、+Y 上、+Z 东；配置与位置文件中的
//   (x,y,z) = (北, 东, 高)；传统基元用 X/Z/Y（Z 为高度），经 XYZ2XZY 换到 Y 向上；
//   长度单位 m；体元坐标以 stepsize_surface（体元边长）为单位；旋转角单位为度，
//   实例矩阵用绕 y 轴 -angle 的旋转。
// ==========================================================================

//
// Created by admin on 2024/1/24.
//

#include "../io/engine_environment.h"
#include "scene.h"
#include "hexvoxel.h"
#include "hexneighbors.h"
#include "hexprojection.h"
#include "voxel_placement.h"
#include "../compute/cpu_executor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gdal_priv.h>
#include <omp.h>


namespace {

// 体元坐标是否落在计算域 [0,N) 内。竖直方向用与 OBJ 路径相同的
// sceneSize.z/stepsize_surface 计算层数（voxelSize_XZY.y 在此处并未赋值）。
template <typename IO>
bool insideVoxelDomain(const IO& io, const glm::ivec3& id) {
    const int height = std::max(1, static_cast<int>(std::ceil(
        io.sceneSize_XYZ.z / std::max(0.01f, io.stepsize_surface))));
    return id.x >= 0 && id.y >= 0 && id.z >= 0
        && id.x < io.voxelSize_XZY.x && id.y < height && id.z < io.voxelSize_XZY.z;
}

// DEM 高程场缓存：path 为请求的文件路径；values 为 width×height 的行主序高程（m，
// 无效像元已替换为最小值）；minimum 为有效高程的最小值；valid 表示读取成功。
struct DemHeightField {
    std::string path;
    int width{0};
    int height{0};
    float minimum{0.0f};
    std::vector<float> values;
    bool valid{false};
};

// 作用：按背景的 DEM 文件读取高程栅格，并缓存最近一次读取的结果（同路径不重复读）。
// 输入：background（isDEM 为假时视为无 DEM，返回 valid=false 的空场）。
// 说明：读取波段 1 为 float32；nodata/非有限像元统一替换为有效高程最小值，
//       使其落在“基准面”上；少于 2×2 个像元、打不开或全无效都抛异常。
// 缓存语义：成功时才把整个结果一次性放进缓存（读取过程中只写局部对象）；失败时记住该路径与错误信息，
//       之后同一路径的每次调用都重新抛出同一个错误，而不是命中半成品缓存后静默返回“平地”。
//       读取与缓存替换受互斥锁保护（场景构建可能并行调用）。
namespace {
// 通过 GDAL 读取指定 DEM，并保留源路径供后续诊断。
DemHeightField loadDemHeightField(const std::string& requested)
{
    DemHeightField loaded;
    loaded.path = requested;
    GDALAllRegister();
    GDALDataset* dataset = static_cast<GDALDataset*>(GDALOpen(requested.c_str(), GA_ReadOnly));
    if (!dataset || dataset->GetRasterCount() < 1) {
        if (dataset) GDALClose(dataset);
        throw std::runtime_error("Cannot open DEM: " + requested);
    }
    loaded.width = dataset->GetRasterXSize();
    loaded.height = dataset->GetRasterYSize();
    if (loaded.width < 2 || loaded.height < 2) {
        GDALClose(dataset);
        throw std::runtime_error("DEM must contain at least 2 x 2 cells: " + requested);
    }
    loaded.values.resize(static_cast<size_t>(loaded.width) * loaded.height);
    GDALRasterBand* band = dataset->GetRasterBand(1);
    int hasNoData = 0;
    const double noData = band->GetNoDataValue(&hasNoData);
    const CPLErr readResult = band->RasterIO(
        GF_Read, 0, 0, loaded.width, loaded.height, loaded.values.data(),
        loaded.width, loaded.height, GDT_Float32, 0, 0);
    GDALClose(dataset);
    if (readResult != CE_None) throw std::runtime_error("Cannot read DEM elevations: " + requested);

    loaded.minimum = std::numeric_limits<float>::infinity();
    for (float value : loaded.values) {
        if (!std::isfinite(value) || (hasNoData && value == static_cast<float>(noData))) continue;
        loaded.minimum = std::min(loaded.minimum, value);
    }
    if (!std::isfinite(loaded.minimum)) throw std::runtime_error("DEM contains no valid elevations: " + requested);
    for (float& value : loaded.values) {
        if (!std::isfinite(value) || (hasNoData && value == static_cast<float>(noData))) value = loaded.minimum;
    }
    loaded.valid = true;
    return loaded;
}
}  // namespace

// 按路径缓存高程场或上次加载失败信息，用锁串行化缓存更新。
const DemHeightField& demHeightField(const Background& background)
{
    static std::mutex cacheMutex;
    static DemHeightField cached;
    static std::string failedPath;
    static std::string failedMessage;
    const std::string requested = background.isDEM ? background.DEMFile : std::string{};
    std::lock_guard<std::mutex> lock(cacheMutex);
    if (cached.path == requested) return cached;
    if (!requested.empty() && failedPath == requested) throw std::runtime_error(failedMessage);
    if (requested.empty()) {
        cached = {};
        return cached;
    }
    try {
        cached = loadDemHeightField(requested);
    } catch (const std::exception& error) {
        cached = {};   // 不留半成品：path 保持为空，下一次调用不会命中它
        failedPath = requested;
        failedMessage = error.what();
        throw;
    }
    failedPath.clear();
    failedMessage.clear();
    return cached;
}

// 作用：求场景平面位置 (x, z) 处 DEM 相对其最小高程的高度（m，非负），用于抬升地形。
// 说明：把场景范围 sceneSize 线性拉伸到整幅 DEM 后做双线性插值；
//       x 映射为行（翻转，x 大者靠图像上方）、z 映射为列。无 DEM 时返回 0。
float demHeightAboveMinimum(const Background& background, float x, float z)
{
    const DemHeightField& dem = demHeightField(background);
    if (!dem.valid) return 0.0f;
    // DEFERRED[中] 物理: 第一个坐标 x 映射到 DEM 行（并翻转）、第二个坐标映射到 DEM 列；若场景 x=东、y=北（SensorXml 注释如此约定），则 DEM 被转置/旋转 90°。另外 DEM 被直接拉伸到 sceneSize，忽略其 GeoTransform 像元大小与原点，sceneSize<1 m 时还被钳到 1；建议：确认轴约定（x→列、y→行翻转），并按 GeoTransform 将世界坐标换算到像元坐标。
    const float u = std::clamp(z / std::max(1.0f, background.sceneSize.y), 0.0f, 1.0f) * (dem.width - 1);
    const float v = (1.0f - std::clamp(
        x / std::max(1.0f, background.sceneSize.x), 0.0f, 1.0f))
        * (dem.height - 1);
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    const int x1 = std::min(dem.width - 1, x0 + 1);
    const int y1 = std::min(dem.height - 1, y0 + 1);
    const auto at = [&dem](int column, int row) {
        return dem.values[static_cast<size_t>(row) * dem.width + column];
    };
    const float top = at(x0, y0) * (1.0f - (u - x0)) + at(x1, y0) * (u - x0);
    const float bottom = at(x0, y1) * (1.0f - (u - x0)) + at(x1, y1) * (u - x0);
    return std::max(0.0f, top * (1.0f - (v - y0)) + bottom * (v - y0) - dem.minimum);
}

// 作用：判断参与介质（雾/火焰）体元是否保留。structureType 非 2（雾）整块保留；
//       structureType==2（火焰）把基元当作包围盒，在其中雕刻出向上收窄的确定性火焰形。
// 输入：canopy、体元在基元内的局部索引 localVoxel、基元 shape、体元边长 stepSize（m）。
// 说明：形状完全由体元位置决定（无随机数），保证多次运行及 VoxelRT/VoxelEB 一致。
bool keepParticipatingMediumVoxel(const Canopy& canopy,
                                  const glm::ivec3& localVoxel,
                                  const Shape& shape,
                                  float stepSize)
{
    // Fog occupies its complete primitive. Fire uses the primitive only as a
    // bounding volume and is narrowed into a deterministic, upward flame.
    if (canopy.structureType != 2) return true;

    // 步骤 1：把体元索引换算为基元内归一化坐标：x、z ∈ [-0.5,0.5] 以中心为 0，y ∈ [0,1] 自下而上。
    const int sizeX = std::max(1, static_cast<int>(std::ceil(shape.length / stepSize)));
    const int sizeY = std::max(1, static_cast<int>(std::ceil(shape.height / stepSize)));
    const int sizeZ = std::max(1, static_cast<int>(std::ceil(shape.width / stepSize)));
    const float x = (static_cast<float>(localVoxel.x) + 0.5f) / sizeX - 0.5f;
    const float y = std::clamp((static_cast<float>(localVoxel.y) + 0.5f) / sizeY, 0.0f, 1.0f);
    const float z = (static_cast<float>(localVoxel.z) + 0.5f) / sizeZ - 0.5f;

    // A small height-dependent displacement makes the flame asymmetric while
    // keeping it reproducible between runs and between VoxelRT/VoxelEB.
    // 步骤 2：火焰截面为圆：中心随高度正弦漂移，半径随高度由 0.56 缩到 0.08，
    //       再叠加边缘扰动；距离不超过 radius+edgeNoise 的体元保留。
    //       各系数是外观经验值（无物理依据）。
    constexpr float pi = 3.14159265358979323846f;
    const float centreX = 0.075f * y * std::sin(2.0f * pi * (1.35f * y + 0.11f));
    const float centreZ = 0.055f * y * std::sin(2.0f * pi * (1.85f * y + 0.37f));
    const float radius = 0.08f + 0.48f * (1.0f - std::pow(y, 0.72f));
    const float edgeNoise = 0.035f * std::sin(
        17.0f * x + 13.0f * z + 9.0f * y + 0.7f);
    const float radialDistance = std::sqrt(
        (x - centreX) * (x - centreX) + (z - centreZ) * (z - centreZ));
    return radialDistance <= radius + edgeNoise;
}

// 作用：把 DEM 背景做成“阶梯状”的体元地表网格（每个 stepSize 方形格一个柱体顶面）。
// 输入：background（范围 sceneSize 与 DEM）、stepSize（体元边长，m）。
// 输出：PrimMesh——顶点位置以体元为单位（x=列、y=行、z=柱顶高度的体元数），
//       voxelIds 为每格的 (column,row,top-1)，即每格地表体元。
// 说明：相邻格高度不同时补竖直侧壁，避免地形出现裂缝；每格一个顶面保持“一格一状态”。
PrimMesh createVoxelDemBackground(const Background& background, float stepSize)
{
    PrimMesh mesh;
    mesh.meshId = 0;
    mesh.nVertices = 0;
    mesh.nIndices = 0;
    if (!(stepSize > 0.0f) || !std::isfinite(stepSize))
        throw std::runtime_error("DEM background step size must be a finite positive value: " +
                                 std::to_string(stepSize));
    // 步骤 1：格数取场景边长除以体元边长并向下取整（至少 1 格）；尾部不足一格的部分被舍去。
    const int columns = std::max(1, static_cast<int>(std::floor(background.sceneSize.x / stepSize)));
    const int rows = std::max(1, static_cast<int>(std::floor(background.sceneSize.y / stepSize)));
    std::vector<float> tops(static_cast<size_t>(columns) * rows);
    const auto topAt = [&tops, rows](int column, int row) -> float& {
        return tops[static_cast<size_t>(column) * rows + row];
    };
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < rows; ++row) {
            // 步骤 2：取每格中心处的 DEM 相对高度，除以 stepSize 向下取整，得到柱顶高度（体元数）。
            const float x0 = column * stepSize;
            const float x1 = std::min(background.sceneSize.x, (column + 1) * stepSize);
            const float y0 = row * stepSize;
            const float y1 = std::min(background.sceneSize.y, (row + 1) * stepSize);
            topAt(column, row) = std::floor(demHeightAboveMinimum(
                background, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f) / stepSize);
        }
    }
    // 步骤 3：生成网格——appendTriangle/appendQuad 追加无共享顶点的三角形（四边形拆为两个三角形）。
    const auto appendTriangle = [&mesh](const glm::vec3& a,
                                        const glm::vec3& b,
                                        const glm::vec3& c) {
        for (const glm::vec3& point : {a, b, c}) {
            VertexAttribute vertex{};
            vertex.pos = point;
            mesh.vertices.emplace_back(vertex);
            mesh.indices.emplace_back(mesh.nVertices++);
            ++mesh.nIndices;
        }
    };
    const auto appendQuad = [&appendTriangle](const glm::vec3& a,
                                              const glm::vec3& b,
                                              const glm::vec3& c,
                                              const glm::vec3& d) {
        appendTriangle(a, b, c);
        appendTriangle(a, c, d);
    };
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < rows; ++row) {
            const float x0 = static_cast<float>(column);
            const float x1 = static_cast<float>(column + 1);
            const float y0 = static_cast<float>(row);
            const float y1 = static_cast<float>(row + 1);
            // Keep the terrain surface and its NanoVDB state in the same cell.
            // 步骤 4：每格输出一个水平顶面，高度为柱顶体元数。
            const float surfaceTop = topAt(column, row);
            appendQuad({x0, y0, surfaceTop}, {x0, y1, surfaceTop},
                       {x1, y1, surfaceTop}, {x1, y0, surfaceTop});

            // Close every height transition. This avoids open terrain cracks
            // while retaining the original stable one-cell/one-state mapping.
            if (column + 1 < columns) {
                const float neighborTop = topAt(column + 1, row);
                if (surfaceTop > neighborTop) {
                    appendQuad({x1, y0, neighborTop}, {x1, y1, neighborTop},
                               {x1, y1, surfaceTop}, {x1, y0, surfaceTop});
                } else if (neighborTop > surfaceTop) {
                    appendQuad({x1, y0, surfaceTop}, {x1, y0, neighborTop},
                               {x1, y1, neighborTop}, {x1, y1, surfaceTop});
                }
            }
            if (row + 1 < rows) {
                const float neighborTop = topAt(column, row + 1);
                if (surfaceTop > neighborTop) {
                    appendQuad({x0, y1, neighborTop}, {x0, y1, surfaceTop},
                               {x1, y1, surfaceTop}, {x1, y1, neighborTop});
                } else if (neighborTop > surfaceTop) {
                    appendQuad({x0, y1, surfaceTop}, {x1, y1, surfaceTop},
                               {x1, y1, neighborTop}, {x0, y1, neighborTop});
                }
            }
            mesh.voxelIds.emplace_back(column, row, surfaceTop - 1.0f);
        }
    }
    return mesh;
}

// 整数体元坐标及其哈希，作为 OBJ 体元化时 unordered_map/unordered_set 的键。
struct ObjVoxelCoord {
    int x;
    int y;
    int z;

    // 仅当三个整数格点坐标逐项相等时视为同一键。
    bool operator==(const ObjVoxelCoord& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct ObjVoxelCoordHash {
    // 组合三个坐标的哈希值，配合格点相等判断用于查重。
    size_t operator()(const ObjVoxelCoord& value) const noexcept {
        size_t seed = std::hash<int>{}(value.x);
        seed ^= std::hash<int>{}(value.y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        seed ^= std::hash<int>{}(value.z) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        return seed;
    }
};

// 裁剪用的定容多边形（不分配堆内存）。每次裁剪每个输入顶点最多输出 2 个顶点，三角形经 6 个平面后不超过 3×2^6 = 192。
struct VoxelPolygon {
    std::array<glm::vec3, 192> points;
    size_t count = 0;
    // 在裁剪多边形末尾写入顶点；调用者需保证容量足够。
    void push(const glm::vec3& point) { points[count++] = point; }
};

// 作用：用轴对齐平面 point[axis]=plane 裁剪凸多边形（Sutherland–Hodgman，单平面）。
// 输入：keepGreater 为真保留 ≥ plane 一侧，否则保留 ≤ plane 一侧（含 1e-6 容差）。
// 输出：result 为裁剪后的多边形顶点（可能为空）；与平面近平行（|分母|≤1e-8）的边不求交点。
void clipVoxelPolygon(const VoxelPolygon& source, VoxelPolygon& result,
                      int axis, float plane, bool keepGreater)
{
    result.count = 0;
    if (source.count == 0) return;

    auto inside = [axis, plane, keepGreater](const glm::vec3& point) {
        return keepGreater ? point[axis] >= plane - 1.0e-6f
                           : point[axis] <= plane + 1.0e-6f;
    };

    glm::vec3 previous = source.points[source.count - 1];
    bool previousInside = inside(previous);
    for (size_t index = 0; index < source.count; ++index) {
        const glm::vec3& current = source.points[index];
        const bool currentInside = inside(current);
        if (currentInside != previousInside) {
            const float denominator = current[axis] - previous[axis];
            if (std::abs(denominator) > 1.0e-8f) {
                const float t = std::clamp((plane - previous[axis]) / denominator,
                                           0.0f, 1.0f);
                result.push(previous + t * (current - previous));
            }
        }
        if (currentInside) result.push(current);
        previous = current;
        previousInside = currentInside;
    }
}

// 作用：求三角形落在单位体元 [voxel, voxel+1]³ 内的面积（体元单位²）。
// 做法：依次用六个体元面裁剪三角形，再按扇形三角剖分求面积。
float triangleAreaInsideVoxel(const glm::vec3& a, const glm::vec3& b,
                              const glm::vec3& c, const ObjVoxelCoord& voxel)
{
    VoxelPolygon polygon, scratch;
    polygon.push(a);
    polygon.push(b);
    polygon.push(c);
    const int lower[3] = {voxel.x, voxel.y, voxel.z};
    for (int axis = 0; axis < 3 && polygon.count >= 3; ++axis) {
        clipVoxelPolygon(polygon, scratch, axis, static_cast<float>(lower[axis]), true);
        clipVoxelPolygon(scratch, polygon, axis, static_cast<float>(lower[axis] + 1), false);
    }
    if (polygon.count < 3) return 0.0f;

    float area = 0.0f;
    for (size_t index = 1; index + 1 < polygon.count; ++index) {
        area += 0.5f * glm::length(glm::cross(
            polygon.points[index] - polygon.points[0], polygon.points[index + 1] - polygon.points[0]));
    }
    return area;
}

// 作用：场景构建的并行线程数（上限与 facetrtcore.cpp 的 cpuThreadCount 相同）。
int sceneThreadCount() { return std::clamp(omp_get_max_threads(), 1, 32); }

// Winding-independent outward orientation for building shells. OBJ assets do
// not guarantee consistent winding (the urban_block roofs all face down, its
// wall triangles are mixed), yet the shaders use the stored cell normal to
// pick the receiving hemisphere, the solar-visibility start face and the
// direct-beam projection. Triangles are grouped into connected shells (shared
// vertex positions); a point is inside a shell when a vertical ray upward
// crosses an odd number of that shell's non-vertical triangles (open-bottomed
// buildings work, the ray never needs the base), and inside the solid when it
// is inside any shell, so overlapping podium/tower shells and coplanar roofs
// do not cancel. Coordinates are in voxel units.
class SolidClosureIndex {
public:
    // 构造：meshes 为同一建筑群的 OBJ 网格，inverseVoxelSize 为 1/体元边长（m 换算为体元单位）。
    // 步骤 1：顶点按 1/1024 体元量化焊接，并查集合并同一三角形的三个顶点，得到连通壳。
    // 步骤 2：丢弃 xz 投影面积≈0 的竖直三角形（只参与连通，不参与竖直射线求交）。
    // 步骤 3：记录三角形所属壳，并在 xz 平面建立桶网格以加速射线查询。
    SolidClosureIndex(const std::vector<const ObjMesh*>& meshes, float inverseVoxelSize)
    {
        std::unordered_map<ObjVoxelCoord, uint32_t, ObjVoxelCoordHash> vertexIds;
        auto vertexId = [&](const glm::vec3& p) {
            const ObjVoxelCoord key{static_cast<int>(std::lround(p.x * 1024.0f)),
                                    static_cast<int>(std::lround(p.y * 1024.0f)),
                                    static_cast<int>(std::lround(p.z * 1024.0f))};
            const auto inserted = vertexIds.emplace(key, static_cast<uint32_t>(parent_.size()));
            if (inserted.second) parent_.push_back(inserted.first->second);
            return inserted.first->second;
        };
        glm::vec2 lo(std::numeric_limits<float>::max());
        glm::vec2 hi(-std::numeric_limits<float>::max());
        std::vector<uint32_t> firstVertex;
        for (const ObjMesh* mesh : meshes) {
            const size_t count = mesh->indices.size() / 3;
            for (size_t t = 0; t < count; ++t) {
                const uint32_t i0 = mesh->indices[t * 3 + 0];
                const uint32_t i1 = mesh->indices[t * 3 + 1];
                const uint32_t i2 = mesh->indices[t * 3 + 2];
                if (i0 >= mesh->vertices.size() || i1 >= mesh->vertices.size()
                    || i2 >= mesh->vertices.size()) continue;
                Tri tri{mesh->vertices[i0].pos * inverseVoxelSize,
                        mesh->vertices[i1].pos * inverseVoxelSize,
                        mesh->vertices[i2].pos * inverseVoxelSize, 0U};
                const uint32_t va = vertexId(tri.a);
                unite(va, vertexId(tri.b));
                unite(va, vertexId(tri.c));
                // Vertical triangles connect shells but have a degenerate
                // footprint and cannot be crossed by a vertical ray.
                const float footprint = (tri.b.x - tri.a.x) * (tri.c.z - tri.a.z)
                    - (tri.c.x - tri.a.x) * (tri.b.z - tri.a.z);
                if (std::abs(footprint) <= 1.0e-8f) continue;
                tris_.push_back(tri);
                firstVertex.push_back(va);
                for (const glm::vec3& p : {tri.a, tri.b, tri.c}) {
                    lo = glm::min(lo, glm::vec2(p.x, p.z));
                    hi = glm::max(hi, glm::vec2(p.x, p.z));
                }
            }
        }
        // 步骤 3：桶边长至少 4 个体元且使每轴不超过约 1024 桶；每个三角形登记到其 xz 包围盒覆盖的桶。
        if (tris_.empty()) return;
        for (size_t index = 0; index < tris_.size(); ++index)
            tris_[index].shell = find(firstVertex[index]);
        origin_ = lo;
        const glm::vec2 extent = glm::max(hi - lo, glm::vec2(1.0f));
        bucket_ = std::max({4.0f, extent.x / 1024.0f, extent.y / 1024.0f});
        nx_ = static_cast<int>(extent.x / bucket_) + 1;
        nz_ = static_cast<int>(extent.y / bucket_) + 1;
        buckets_.assign(static_cast<size_t>(nx_) * nz_, {});
        for (size_t index = 0; index < tris_.size(); ++index) {
            const Tri& t = tris_[index];
            const int x0 = cellX(std::min({t.a.x, t.b.x, t.c.x}));
            const int x1 = cellX(std::max({t.a.x, t.b.x, t.c.x}));
            const int z0 = cellZ(std::min({t.a.z, t.b.z, t.c.z}));
            const int z1 = cellZ(std::max({t.a.z, t.b.z, t.c.z}));
            for (int z = z0; z <= z1; ++z)
                for (int x = x0; x <= x1; ++x)
                    buckets_[static_cast<size_t>(z) * nx_ + x].push_back(
                        static_cast<uint32_t>(index));
        }
    }

    // 判断闭合检测索引中是否存在可查询的三角形。
    bool empty() const { return tris_.empty(); }

    // 作用：判断点 p（体元单位）是否在任一壳内——自 p 向 +y 发射竖直射线，
    //       统计其穿过各壳三角形的次数，任一壳为奇数即在内部（开底建筑也适用）。
    // 说明：重心坐标 u/v/w 在 xz 平面内判定命中，height 为命中点 y。
    bool inside(glm::vec3 p) const
    {
        if (tris_.empty()) return false;
        // Tiny irrational shift keeps the query off shared edges/vertices.
        p.x += 7.3e-4f;
        p.z += 4.1e-4f;
        if (p.x < origin_.x || p.y != p.y || p.z < origin_.y) return false;
        const int x = static_cast<int>((p.x - origin_.x) / bucket_);
        const int z = static_cast<int>((p.z - origin_.y) / bucket_);
        if (x >= nx_ || z >= nz_) return false;
        std::vector<std::pair<uint32_t, int>> crossings;
        for (uint32_t index : buckets_[static_cast<size_t>(z) * nx_ + x]) {
            const Tri& t = tris_[index];
            const float d = (t.b.x - t.a.x) * (t.c.z - t.a.z)
                - (t.c.x - t.a.x) * (t.b.z - t.a.z);
            const float u = ((t.b.x - p.x) * (t.c.z - p.z)
                - (t.c.x - p.x) * (t.b.z - p.z)) / d;
            const float v = ((t.c.x - p.x) * (t.a.z - p.z)
                - (t.a.x - p.x) * (t.c.z - p.z)) / d;
            const float w = 1.0f - u - v;
            if (u < 0.0f || v < 0.0f || w < 0.0f) continue;
            const float height = u * t.a.y + v * t.b.y + w * t.c.y;
            if (height <= p.y) continue;
            auto found = std::find_if(crossings.begin(), crossings.end(),
                [&](const auto& entry) { return entry.first == t.shell; });
            if (found == crossings.end()) crossings.emplace_back(t.shell, 1);
            else ++found->second;
        }
        for (const auto& entry : crossings)
            if ((entry.second & 1) != 0) return true;
        return false;
    }

    // Returns the facet normal pointing out of the solid. When both sides test
    // alike (hidden faces inside overlapping volumes, open sheets) a mostly
    // horizontal facet is taken as a roof facing up; others keep their winding.
    // 作用：返回朝向实体外部的面元法向。沿 ±normal 偏移 0.02 体元探测内外：
    //       两侧结果不同则据此取向；相同（重叠体内部面、敞开片面）则仅把朝下且
    //       接近水平（|ny|≥0.5）的面翻成朝上（视为屋顶），其余保持原绕序。
    glm::vec3 outward(const glm::vec3& centroid, const glm::vec3& normal) const
    {
        constexpr float offset = 0.02f; // voxel units
        const bool front = inside(centroid + offset * normal);
        const bool back = inside(centroid - offset * normal);
        if (front != back) return front ? -normal : normal;
        return std::abs(normal.y) >= 0.5f && normal.y < 0.0f ? -normal : normal;
    }

private:
    struct Tri { glm::vec3 a, b, c; uint32_t shell; };
    // 沿父指针查找连通分量的根并压缩路径。
    uint32_t find(uint32_t value)
    {
        while (parent_[value] != value) {
            parent_[value] = parent_[parent_[value]];
            value = parent_[value];
        }
        return value;
    }
    // 将两个三角形所属分量的根合并。
    void unite(uint32_t left, uint32_t right)
    {
        left = find(left);
        right = find(right);
        if (left != right) parent_[right] = left;
    }
    // 将世界 X 坐标换算为有效范围内的水平桶号。
    int cellX(float x) const { return std::clamp(static_cast<int>((x - origin_.x) / bucket_), 0, nx_ - 1); }
    // 将世界 Z 坐标换算为有效范围内的另一维桶号。
    int cellZ(float z) const { return std::clamp(static_cast<int>((z - origin_.y) / bucket_), 0, nz_ - 1); }
    std::vector<Tri> tris_;
    std::vector<uint32_t> parent_;
    std::vector<std::vector<uint32_t>> buckets_;
    glm::vec2 origin_{0.0f};
    float bucket_ = 4.0f;
    int nx_ = 0;
    int nz_ = 0;
};

// 作用：把 OBJ 表面网格体元化，返回被表面占据的体元整数坐标（按 x,y,z 字典序排序）。
// 输入：mesh、voxelSize（m）、fillThreshold（体元内表面覆盖比下限，0..1）；
//       rejectedVoxelCount 输出被阈值剔除的体元数；
//       leafDensities（可选）输出每体元的面积密度（表面积/体元体积，m-1 即 m2 m-3）；
//       surfaceNormals（可选）输出每体元面积加权外法向（抵消时为零向量）；
//       closure（可选）用于按几何而非绕序统一法向朝外。
// 说明：覆盖比 = min(1, 体元内表面积 / 体元一个面的面积)。
std::vector<glm::ivec3> voxelizeObjSurface(const ObjMesh& mesh, float voxelSize,
                                           float fillThreshold,
                                           size_t& rejectedVoxelCount,
                                           std::vector<float>* leafDensities = nullptr,
                                           std::vector<glm::vec3>* surfaceNormals = nullptr,
                                           const SolidClosureIndex* closure = nullptr,
                                           const voxel_placement::Transform* transform = nullptr)
{
    if (!(voxelSize > 0.0f)) {
        throw std::runtime_error("OBJ voxelization requires voxelSize > 0");
    }

    struct Coverage { float area = 0.0f; glm::vec3 normal{0.0f}; };
    std::unordered_map<ObjVoxelCoord, Coverage, ObjVoxelCoordHash> covered;
    // 步骤 1：逐三角形累计其落入各体元的面积（及面积加权法向）；坐标先换算为体元单位。
    const float inverseVoxelSize = 1.0f / voxelSize;
    const size_t triangleCount = mesh.indices.size() / 3;

    // 步骤 0（2026-12-05 规模护栏）：先估算要检查的体元格数（各三角形包围盒格数之和）。单位错的 OBJ（毫米当米）
    // 或过细的体元会让体元化跑上几小时、直到被运行超时杀掉，期间没有任何输出；坐标过大时 floor→int 还会溢出。
    // 现在：估算量很大时打印估算与进度；明显不可能完成（> 5×10¹⁰ 次格检查）或坐标超出 int 范围时立即给出原因。
    double estimatedCells = 0.0;
    std::vector<double> triangleCells(triangleCount, 0.0);  // 各三角形包围盒格数，用于限制并行分块的内存
    glm::vec3 extentLower(std::numeric_limits<float>::max()), extentUpper(std::numeric_limits<float>::lowest());
    for (size_t triangle = 0; triangle < triangleCount; ++triangle) {
        glm::vec3 corners[3];
        bool valid = true;
        for (int corner = 0; corner < 3; ++corner) {
            const uint32_t index = mesh.indices[triangle * 3 + corner];
            if (index >= mesh.vertices.size()) { valid = false; break; }
            corners[corner] = mesh.vertices[index].pos * inverseVoxelSize;
            if (transform) {
                const auto result = transform->apply({corners[corner].x, corners[corner].y, corners[corner].z});
                corners[corner] = glm::vec3(result[0], result[1], result[2]);
            }
        }
        if (!valid) continue;
        const glm::vec3 lower = glm::min(corners[0], glm::min(corners[1], corners[2]));
        const glm::vec3 upper = glm::max(corners[0], glm::max(corners[1], corners[2]));
        extentLower = glm::min(extentLower, lower);
        extentUpper = glm::max(extentUpper, upper);
        const glm::vec3 span = glm::floor(upper) - glm::floor(lower) + glm::vec3(1.0f);
        triangleCells[triangle] = static_cast<double>(span.x) * span.y * span.z;
        estimatedCells += triangleCells[triangle];
    }
    if (triangleCount > 0 && extentLower.x <= extentUpper.x) {
        const float largest = std::max({std::abs(extentLower.x), std::abs(extentLower.y), std::abs(extentLower.z),
                                        std::abs(extentUpper.x), std::abs(extentUpper.y), std::abs(extentUpper.z)});
        const glm::vec3 size = (extentUpper - extentLower) * voxelSize;
        if (!std::isfinite(largest) || largest > 1.0e8f || estimatedCells > 5.0e10)
            throw std::runtime_error("OBJ voxelization would test about " + std::to_string(static_cast<long long>(estimatedCells))
                + " voxel cells (model extent " + std::to_string(size.x) + " x " + std::to_string(size.y) + " x "
                + std::to_string(size.z) + " m at " + std::to_string(voxelSize)
                + " m voxels); check the OBJ units (millimetres instead of metres?) or use a larger voxel size");
        if (estimatedCells > 2.0e8)
            std::cerr << "stream-engine: OBJ voxelization of a " << size.x << " x " << size.y << " x " << size.z
                      << " m model will test about " << static_cast<long long>(estimatedCells)
                      << " voxel cells; this can take a while (progress follows)\n";
    }
    const bool reportProgress = estimatedCells > 2.0e8;
    double testedCells = 0.0;
    int reportedPercent = 0;

    // 2026-12-30：三角形按块并行裁剪，每个三角形的命中格先记在自己的列表里；随后按三角形顺序串行累加，
    // 浮点累加次序与逐三角形串行时相同，结果逐位不变。
    struct TriangleCells {
        glm::vec3 normal{0.0f};
        double tested = 0.0;
        std::vector<std::pair<ObjVoxelCoord, float>> cells;
    };
    const auto collectCells = [&](size_t triangle, TriangleCells& output) {
        output.tested = 0.0;
        output.cells.clear();
        const uint32_t ia = mesh.indices[triangle * 3 + 0];
        const uint32_t ib = mesh.indices[triangle * 3 + 1];
        const uint32_t ic = mesh.indices[triangle * 3 + 2];
        if (ia >= mesh.vertices.size() || ib >= mesh.vertices.size() ||
            ic >= mesh.vertices.size()) {
            return;
        }

        glm::vec3 a = mesh.vertices[ia].pos * inverseVoxelSize;
        glm::vec3 b = mesh.vertices[ib].pos * inverseVoxelSize;
        glm::vec3 c = mesh.vertices[ic].pos * inverseVoxelSize;
        const glm::vec3 faceCross = glm::cross(b - a, c - a);
        if (glm::length(faceCross) <= 1.0e-10f) return;
        glm::vec3 faceNormal = glm::normalize(faceCross);
        // Orient by geometry, not winding, before area-weighting so mixed
        // winding cannot cancel or invert a cell normal.
        if (surfaceNormals && closure && !closure->empty())
            faceNormal = closure->outward((a + b + c) / 3.0f, faceNormal);
        if (transform) {
            const auto placed = [&](const glm::vec3& point) {
                const auto result = transform->apply({point.x, point.y, point.z});
                return glm::vec3(result[0], result[1], result[2]);
            };
            a = placed(a); b = placed(b); c = placed(c);
            if (surfaceNormals) faceNormal = glm::normalize(placed(faceNormal));
        }

        // 步骤 2：遍历三角形包围盒内的体元，逐个体元裁剪求面积并累加。
        const glm::vec3 minimum = glm::min(a, glm::min(b, c));
        const glm::vec3 maximum = glm::max(a, glm::max(b, c));
        const int minX = static_cast<int>(std::floor(minimum.x));
        const int minY = static_cast<int>(std::floor(minimum.y));
        const int minZ = static_cast<int>(std::floor(minimum.z));
        const int maxX = static_cast<int>(std::floor(maximum.x));
        const int maxY = static_cast<int>(std::floor(maximum.y));
        const int maxZ = static_cast<int>(std::floor(maximum.z));

        // DEFERRED[中] 性能: 对每个三角形遍历其完整 3D 包围盒并对每格做 6 次多边形裁剪（2026-12-30 起裁剪用固定容量数组、三角形分块并行）；大而倾斜的三角形（如数百米的地面/屋顶，体元 0.1–0.5 m）包围盒体积是表面格数的 O(n) 倍，体元化可能耗时数小时；建议：先做三角形-盒 SAT 测试剔除，或按平面逐层扫描。（2026-12-05 已加估算/进度/上限护栏与坐标范围检查，见步骤 0。）
        output.normal = faceNormal;
        output.tested = static_cast<double>(maxX - minX + 1) * (maxY - minY + 1) * (maxZ - minZ + 1);
        for (int x = minX; x <= maxX; ++x) {
            for (int y = minY; y <= maxY; ++y) {
                for (int z = minZ; z <= maxZ; ++z) {
                    const ObjVoxelCoord key{x, y, z};
                    const float area = triangleAreaInsideVoxel(a, b, c, key);
                    if (area > 1.0e-8f) output.cells.emplace_back(key, area);
                }
            }
        }
    };
    constexpr size_t triangleBlock = 4096;
    constexpr double blockCells = 3.2e7;  // 每块最多检查的格数（至少含 1 个三角形），暂存列表约 0.5 GB 以内
    std::vector<TriangleCells> block(std::min(triangleBlock, triangleCount));
    for (size_t first = 0, count = 0; first < triangleCount; first += count) {
        double cells = triangleCells[first];
        for (count = 1; count < triangleBlock && first + count < triangleCount
             && cells + triangleCells[first + count] <= blockCells; ++count)
            cells += triangleCells[first + count];
        histream::cpu::parallelRanges(count, 16, sceneThreadCount(), [&](size_t begin, size_t end) {
            for (size_t index = begin; index < end; ++index) collectCells(first + index, block[index]);
        });
        for (size_t index = 0; index < count; ++index) {
            const TriangleCells& source = block[index];
            for (const auto& [key, area] : source.cells) {
                Coverage& target = covered[key];
                target.area += area;
                if (surfaceNormals) target.normal += area * source.normal;
            }
            if (reportProgress) {
                testedCells += source.tested;
                const int percent = static_cast<int>(100.0 * testedCells / estimatedCells);
                if (percent >= reportedPercent + 10) {
                    reportedPercent = percent - percent % 10;
                    std::cerr << "stream-engine: OBJ voxelization " << reportedPercent << "%\n";
                }
            }
        }
    }

    // 步骤 3：按覆盖比阈值筛选体元（容差 1e-6），统计被剔除的数量。
    std::vector<glm::ivec3> activeVoxels;
    activeVoxels.reserve(covered.size());
    rejectedVoxelCount = 0;
    const float threshold = std::clamp(fillThreshold, 0.0f, 1.0f);
    for (const auto& entry : covered) {
        const float fillRatio = std::min(1.0f, entry.second.area);
        if (fillRatio + 1.0e-6f < threshold) {
            ++rejectedVoxelCount;
            continue;
        }
        activeVoxels.emplace_back(entry.first.x, entry.first.y, entry.first.z);
    }

    // 步骤 4：排序保证输出顺序确定，与 unordered_map 的遍历顺序无关。
    std::sort(activeVoxels.begin(), activeVoxels.end(),
              [](const glm::ivec3& left, const glm::ivec3& right) {
                  if (left.x != right.x) return left.x < right.x;
                  if (left.y != right.y) return left.y < right.y;
                  return left.z < right.z;
              });
    if (leafDensities) {
        // Covered area is in voxel-face units: area / voxelSize^2.
        leafDensities->clear();
        leafDensities->reserve(activeVoxels.size());
        for (const glm::ivec3& voxel : activeVoxels) {
            leafDensities->push_back(
                covered[ObjVoxelCoord{voxel.x, voxel.y, voxel.z}].area / voxelSize);
        }
    }
    if (surfaceNormals) {
        // Facets whose normals cancel (two-sided sheets) leave a zero vector,
        // which the shaders treat as a horizontal surface.
        surfaceNormals->clear();
        surfaceNormals->reserve(activeVoxels.size());
        for (const glm::ivec3& voxel : activeVoxels) {
            const Coverage& coverage = covered[ObjVoxelCoord{voxel.x, voxel.y, voxel.z}];
            const glm::vec3 sum = coverage.normal;
            const float length = glm::length(sum);
            surfaceNormals->push_back(length > 0.25f * coverage.area
                ? sum / length : glm::vec3(0.0f));
        }
    }
    return activeVoxels;
}

// 作用：按名称查表取 id，名称不存在则抛异常（用于必填绑定）。kind 仅用于报错文字。
template <typename MapType>
int requiredId(const MapType& values, const std::string& name, const char* kind)
{
    const auto found = values.find(name);
    if (found == values.end())
        throw std::runtime_error(std::string("Unknown ") + kind + " name: '" + name + "'");
    return found->second;
}

// Optional bindings (thermal, canopy, material) keep id 0 when the name is
// unknown, but no longer silently.
// 作用：可选绑定（热/冠层/材质）按实例序号取名称对应的 id；名称列表比实例数短时沿用最后一项；
//       名称未知时返回 0 并（每个名称只）向 stderr 警告一次；占位表（__default_ 开头）直接用其唯一项。
template <typename MapType>
int mappedId(const MapType& values, const std::vector<std::string>& names,
             size_t index, const char* kind)
{
    if (names.empty() || values.empty()) return 0;
    const std::string& name = names[std::min(index, names.size() - 1)];
    const auto found = values.find(name);
    if (found != values.end()) return found->second;
    // Placeholder tables (e.g. VoxelEB without thermal entries) are not configurable.
    if (values.size() == 1 && values.begin()->first.rfind("__default_", 0) == 0)
        return values.begin()->second;
    static std::set<std::string> reported;
    if (reported.insert(std::string(kind) + '\n' + name).second) {
        std::cerr << "Warning: unknown " << kind << " name '" << name
                  << "', using the first " << kind << " entry" << std::endl;
    }
    return 0;
}

// Spectral bindings are required, as in RayTracing.
// 作用：必填绑定（光谱）按实例序号取 id；缺绑定或名称未知都抛异常。
template <typename MapType>
int requiredMappedId(const MapType& values, const std::vector<std::string>& names,
                     size_t index, const char* kind)
{
    if (names.empty()) throw std::runtime_error(std::string("Missing ") + kind + " binding");
    return requiredId(values, names[std::min(index, names.size() - 1)], kind);
}

// 作用：按名称查 id，不存在时返回 0（不报错、不警告）。
template <typename MapType>
int idOrZero(const MapType& values, const std::string& name)
{
    const auto found = values.find(name);
    return found == values.end() ? 0 : found->second;
}

// 作用：同 idOrZero，但名称不存在时向 stderr 警告一次（每个名称只警告一次），结果仍取 0 号。
// 用途：VoxelRT 背景的水体/土壤参数集——VoxelEB 对同一绑定名称不存在时抛异常，VoxelRT 为兼容旧工程
//       保留回退 0 号的行为（不改计算结果），但不再静默。
template <typename MapType>
int idOrZeroWarn(const MapType& values, const std::string& name, const char* kind)
{
    const auto found = values.find(name);
    if (found != values.end()) return found->second;
    static std::set<std::string> reported;
    if (reported.insert(std::string(kind) + '\n' + name).second) {
        std::cerr << "Warning: unknown " << kind << " name '" << name
                  << "', using the first " << kind << " entry" << std::endl;
    }
    return 0;
}

// A primitive building always creates wall and roof meshes. A single schema
// binding applies to both; the optional second binding overrides the roof.
// 作用：规整基元建筑实体——把墙/屋顶双绑定补齐为两项，并在需要时从位置文件读取实例。
// 位置文件每行 3–5 个数：x y z [scale [rotation]]，缺省 scale=1、rotation=0
// （rotation 以度为单位，传给 voxel_placement::Transform）；非法行、scale≤0 或文件内无实例都抛异常。
// 副作用：重写 entity 的 meshNames/spectralNames/canopyNames/propNames 及
// primDistributions/scales/rotations（后两者与实例数对齐，缺省补 1 与 0）。
void preparePrimitiveBuilding(PrimEntity& entity)
{
    if (entity.meshNames.empty() || entity.meshNames.size() > 2)
        throw std::runtime_error("Primitive building requires one binding or a wall/roof pair: " + entity.primitiveName);
    const auto expand = [&entity](std::vector<std::string>& names, const char* field) {
        if (names.empty() || names.size() > 2)
            throw std::runtime_error(std::string("Invalid primitive building ") + field + ": " + entity.primitiveName);
        if (names.size() == 1) names.push_back(names.front());
    };
    expand(entity.meshNames, "mesh bindings");
    expand(entity.spectralNames, "spectral bindings");
    expand(entity.canopyNames, "canopy bindings");
    expand(entity.propNames, "material bindings");

    if (entity.isdisFromFile) {
        size_t skippedRows = 0;
        const auto rows = Utils::readNumericRows(entity.distributefile, "building position file", skippedRows);
        if (skippedRows > 0)
            throw std::runtime_error("Invalid building position row: " + entity.distributefile);
        entity.primDistributions.clear();
        entity.scales.clear();
        entity.rotations.clear();
        for (const auto& values : rows) {
            if (values.size() < 3 || values.size() > 5)
                throw std::runtime_error("Invalid building position row: " + entity.distributefile);
            const float scale = values.size() > 3 ? values[3] : 1.0f;
            const float rotation = values.size() > 4 ? values[4] : 0.0f;
            if (!(scale > 0.0f)) throw std::runtime_error("Building instance scale must be positive: " + entity.distributefile);
            entity.primDistributions.emplace_back(values[0], values[1], values[2]);
            entity.scales.push_back(scale);
            entity.rotations.push_back(rotation);
        }
        if (entity.primDistributions.empty())
            throw std::runtime_error("Building position file contains no instances: " + entity.distributefile);
    }
    entity.scales.resize(entity.primDistributions.size(), 1.0f);
    entity.rotations.resize(entity.primDistributions.size(), 0.0f);
    if (entity.isheightFromFile) {
        for (size_t i = 0; i < entity.primDistributions.size(); ++i)
            if (!voxel_placement::Transform(entity.scales[i], entity.rotations[i]).identity())
                throw std::runtime_error("A building height raster cannot be rotated or scaled: " + entity.primitiveName);
    }
}

// 准备树冠基元的分布信息，支持从位置文件读取实例。
void preparePrimitiveCrown(PrimEntity& entity)
{
    if (entity.isdisFromFile) {
        const auto records = Utils::readPositionFile(entity.distributefile);
        entity.primDistributions.resize(records.size());
        entity.scales.resize(records.size());
        entity.rotations.resize(records.size());
        for (size_t i = 0; i < records.size(); ++i) {
            entity.primDistributions[i] = glm::vec3(records[i].x, records[i].y, records[i].z);
            entity.scales[i] = records[i].scale;
            entity.rotations[i] = records[i].rotation;
        }
    }
    entity.scales.resize(entity.primDistributions.size(), 1.0f);
    entity.rotations.resize(entity.primDistributions.size(), 0.0f);
}

// 根据实例的变换需求清理不再使用的原型网格。
template<typename IO>
void removeUnusedPrimitiveMeshes(const PrimEntity& entity, const std::shared_ptr<IO>& modelio)
{
    for (size_t i = 0; i < entity.primDistributions.size(); ++i)
        if (voxel_placement::Transform(entity.scales[i], entity.rotations[i]).identity()) return;
    modelio->m_meshio->primMeshes.resize(modelio->n_modelmesh);
    modelio->m_meshio->meshLinks.resize(modelio->n_modelmesh);
}

// 将局部原型的占据体元按实例变换映射到场景网格。
template<typename IO, typename Accessor>
std::vector<voxel_placement::Cell> placePrimitive(const IO& modelio, Accessor& accessor,
    const PrimMesh& prototype, const PrimMesh* roof, const voxel_placement::Transform& transform, glm::ivec3 origin)
{
    std::vector<voxel_placement::Cell> local;
    local.reserve(prototype.voxelIds.size() + (roof ? roof->voxelIds.size() : 0));
    const auto append = [&](const PrimMesh& mesh) {
        for (const glm::ivec3 cell : mesh.voxelIds) local.push_back({cell.x, cell.y, cell.z});
    };
    append(prototype);
    if (roof) append(*roof);
    const int height = std::max(1, static_cast<int>(std::ceil(modelio.sceneSize_XYZ.z / std::max(0.01f, modelio.stepsize_surface))));
    auto cells = voxel_placement::rasterize(local, transform, {origin.x, origin.y, origin.z},
                                           {modelio.voxelSize_XZY.x, height, modelio.voxelSize_XZY.z});
    cells.erase(std::remove_if(cells.begin(), cells.end(), [&](const voxel_placement::Cell& cell) {
        return accessor.getValue(nanovdb::Coord(cell[0], cell[1], cell[2])) >= 0;
    }), cells.end());
    return cells;
}

// 向场景的基元网格表追加世界坐标下的实例几何。
template<typename IO>
int appendWorldPrimitive(IO& modelio, PrimMesh mesh, const MeshLink& material)
{
    auto& meshes = *modelio.m_meshio;
    const int meshId = static_cast<int>(meshes.primMeshes.size());
    mesh.meshId = meshId;
    meshes.primMeshes.push_back(std::move(mesh));
    meshes.meshLinks.push_back(material);
    const glm::vec3 half(std::floor(modelio.voxelSize_XZY.x / 2.0f + 0.5f), 0,
                         std::floor(modelio.voxelSize_XZY.z / 2.0f + 0.5f));
    Instance instance{};
    instance.meshId = meshId;
    instance.object2worldMatrix = glm::translate(glm::mat4(1), -half);
    instance.world2objectMatrix = glm::translate(glm::mat4(1), half);
    modelio.m_instanceio->instances.push_back(instance);
    InstanceLink link{};
    link.meshId = static_cast<uint32_t>(meshId);
    modelio.m_instanceio->instanceLinks.push_back(link);
    return modelio.n_instance++;
}

// 按实例姿态放置树冠并登记变换后的体元。
template<typename IO, typename Accessor>
void addTransformedCrown(IO& modelio, Accessor& accessor, const PrimMesh& prototype, const MeshLink& material,
                         const voxel_placement::Transform& transform, const glm::ivec3& origin)
{
    const auto cells = placePrimitive(modelio, accessor, prototype, nullptr, transform, origin);
    if (cells.empty()) return;
    std::vector<glm::ivec3> ids;
    ids.reserve(cells.size());
    for (const auto& cell : cells) ids.emplace_back(cell[0], cell[1], cell[2]);
    const bool solid = material.type != static_cast<int>(Type::VEGETATION);
    const int instance = appendWorldPrimitive(modelio, VoxelDesigner{}.createTriVoxels(ids, solid), material);
    for (const auto& id : ids) {
        VoxelLink link{};
        link.voxelId = id;
        link.instanceId = instance;
        link.isValid = 1;
        accessor.setValue(nanovdb::Coord(id.x, id.y, id.z), modelio.n_voxel++);
        modelio.m_voxelio->voxellinks.push_back(link);
    }
}

// 将建筑原型放入世界网格，保留建筑表面分类。
template<typename IO, typename Accessor>
void addTransformedBuilding(IO& modelio, Accessor& accessor, const PrimMesh& prototype, const PrimMesh& top,
                            const MeshLink& wallMaterial, const MeshLink& roofMaterial,
                            const voxel_placement::Transform& transform, const glm::ivec3& origin)
{
    using voxel_placement::Cell;
    const auto cells = placePrimitive(modelio, accessor, prototype, &top, transform, origin);
    if (cells.empty()) return;
    PrimMesh wall{}, roof{};
    std::unordered_map<Cell, int5, voxel_boundary::Hash> validity;
    voxel_boundary::emit(cells, [&](const voxel_boundary::Quad& quad, const Cell& normal) {
        if (normal[1] < 0) return;
        const int face = normal[2] > 0 ? 0 : normal[2] < 0 ? 1 : normal[0] < 0 ? 2 : normal[0] > 0 ? 3 : 4;
        Cell owner;
        for (int axis = 0; axis < 3; ++axis) {
            float minimum = quad[0][axis];
            for (int corner = 1; corner < 4; ++corner) minimum = std::min(minimum, quad[corner][axis]);
            owner[axis] = static_cast<int>(minimum) - (normal[axis] > 0 ? 1 : 0);
        }
        validity[owner].values[face] = 1;
        PrimMesh& part = normal[1] > 0 ? roof : wall;
        for (const int index : {0, 1, 2, 0, 2, 3}) {
            const auto& point = quad[index];
            part.indices.push_back(static_cast<uint32_t>(part.vertices.size()));
            part.vertices.push_back(VertexAttribute{glm::vec3(point[0], point[1], point[2])});
        }
    });
    for (PrimMesh* part : {&wall, &roof}) {
        part->nVertices = static_cast<uint32_t>(part->vertices.size());
        part->nIndices = static_cast<uint32_t>(part->indices.size());
    }
    const int wallInstance = appendWorldPrimitive(modelio, std::move(wall), wallMaterial);
    const int roofInstance = appendWorldPrimitive(modelio, std::move(roof), roofMaterial);
    for (const Cell& cell : cells) {
        const auto found = validity.find(cell);
        const int5 faces = found == validity.end() ? int5{} : found->second;
        accessor.setValue(nanovdb::Coord(cell[0], cell[1], cell[2]), modelio.n_voxel);
        for (int face = 0; face < 5; ++face) {
            VoxelLink link{};
            link.voxelId = glm::ivec3(cell[0], cell[1], cell[2]);
            link.instanceId = face == 4 ? roofInstance : wallInstance;
            link.faceId = face + 1;
            link.isValid = faces.values[face];
            modelio.m_voxelio->voxellinks.push_back(link);
            ++modelio.n_voxel;
        }
    }
}

// 以下四个结构用于“异质性体元（HEX）”的世界体元混合累加：
//   RotatedHexContribution：单个实例（已按实例旋转）对一个世界体元的贡献——三个轴向的
//     投影面积、投影覆盖位掩码（sampleN×sampleN 像素，每像素 1 位）、rho、采样分辨率；
//   HexCategoryAccum：同一世界体元内按（类型、光谱、热属性）分类累加的投影面积/掩码/rho；
//   HexWorldAccum：一个世界体元的汇总（各类别 + 三轴联合掩码 + 关联的体元链接下标）；
//   HexMixAccumulator：世界体元坐标 → HexWorldAccum 的表，由 finalizeHexMixtures 消费。
struct RotatedHexContribution {
    std::array<float, 3> projectedArea{{0.0f, 0.0f, 0.0f}};
    std::array<std::vector<std::uint64_t>, 3> coverMask;
    float rho{0.0f};
    int sampleN{0};
};

struct HexCategoryAccum {
    int type{0};
    int spectralId{0};
    MeshLink prototype{};
    std::array<double, 3> projectedArea{{0.0, 0.0, 0.0}};
    std::array<std::vector<std::uint64_t>, 3> coverMask;
    double rho{0.0};
};

struct HexWorldAccum {
    ObjVoxelCoord coord{};
    int sampleN{0};
    std::vector<int> linkIndices;
    std::array<std::vector<std::uint64_t>, 3> unionMask;
    std::vector<HexCategoryAccum> categories;
};

struct HexMixAccumulator {
    std::unordered_map<ObjVoxelCoord, HexWorldAccum, ObjVoxelCoordHash> cells;
};

// 作用：把 source 位掩码按位或并入 destination（必要时扩容，扩出部分补 0）。
void orMask(std::vector<std::uint64_t>& destination,
            const std::vector<std::uint64_t>& source)
{
    if (destination.size() < source.size()) destination.resize(source.size(), 0U);
    for (std::size_t i = 0; i < source.size(); ++i) destination[i] |= source[i];
}

// 作用：统计位掩码中置 1 的位数（即被投影覆盖的像素数）。
std::uint64_t maskPopulation(const std::vector<std::uint64_t>& mask)
{
    std::uint64_t result = 0;
    for (std::uint64_t word : mask) {
        while (word != 0U) {
            word &= word - 1U;
            ++result;
        }
    }
    return result;
}

// 作用：把第 pixel 个像素置 1；掩码为空时按 pixelCount 一次性分配（64 像素/字）。
void setMaskPixel(std::vector<std::uint64_t>& mask, std::size_t pixel,
                  std::size_t pixelCount)
{
    if (mask.empty()) mask.assign((pixelCount + 63U) / 64U, 0U);
    mask[pixel / 64U] |= std::uint64_t{1} << (pixel % 64U);
}

// 作用：把 OBJ 体元化得到的一个异质体元结果绕竖直轴（y）旋转 90° 的整数倍，
//       以匹配建筑等实例的旋转。输入：source（三轴投影面积与覆盖掩码）、sampleN（投影
//       掩码边长）、rotationDegrees（度）；输出：旋转后的三轴面积、掩码与 rho。
// 说明：每转 90° 做 (x,z)→(z,N-1-x)；奇数次转动使 x、z 两个轴向的投影互换，y 向不变。
RotatedHexContribution rotateHexContribution(const hexvoxel::VoxelResult& source,
                                              int sampleN, float rotationDegrees)
{
    RotatedHexContribution result;
    result.rho = source.hex.rho;
    result.sampleN = sampleN;
    if (rotationDegrees == 0.0f) {
        result.projectedArea = source.projectedArea;
        result.coverMask = source.coverMask;
        return result;
    }
    // This integer permutation applies only to exact quarter-turns.
    const int turns = (static_cast<int>(-rotationDegrees / 90.0f) + 4) % 4;
    const std::size_t pixelCount = static_cast<std::size_t>(sampleN) * sampleN;

    auto rotateXZ = [sampleN, turns](int x, int z) {
        for (int turn = 0; turn < turns; ++turn) {
            const int nextX = z;
            const int nextZ = sampleN - 1 - x;
            x = nextX;
            z = nextZ;
        }
        return std::array<int, 2>{{x, z}};
    };

    // 对每个投影轴：面积搬到旋转后对应的轴；掩码逐像素还原为体元内 (x,y,z) 平面坐标，
    // 旋转 (x,z) 后再投影到目标轴的 (u,v) 平面。轴 0/1/2 的像素坐标分别为 (y,z)/(x,z)/(x,y)。
    for (int sourceAxis = 0; sourceAxis < 3; ++sourceAxis) {
        const int destinationAxis = (turns & 1) != 0
            ? (sourceAxis == 0 ? 2 : (sourceAxis == 2 ? 0 : 1))
            : sourceAxis;
        result.projectedArea[destinationAxis] += source.projectedArea[sourceAxis];
        const auto& sourceMask = source.coverMask[sourceAxis];
        for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
            if (pixel / 64U >= sourceMask.size()
                || (sourceMask[pixel / 64U] &
                    (std::uint64_t{1} << (pixel % 64U))) == 0U) continue;
            const int u = static_cast<int>(pixel % static_cast<std::size_t>(sampleN));
            const int v = static_cast<int>(pixel / static_cast<std::size_t>(sampleN));
            int x = 0, y = 0, z = 0;
            if (sourceAxis == 0) { y = u; z = v; }
            else if (sourceAxis == 1) { x = u; z = v; }
            else { x = u; y = v; }
            const auto rotated = rotateXZ(x, z);
            x = rotated[0]; z = rotated[1];
            int destinationU = 0, destinationV = 0;
            if (destinationAxis == 0) { destinationU = y; destinationV = z; }
            else if (destinationAxis == 1) { destinationU = x; destinationV = z; }
            else { destinationU = x; destinationV = y; }
            setMaskPixel(result.coverMask[destinationAxis],
                         static_cast<std::size_t>(destinationV) * sampleN
                             + destinationU,
                         pixelCount);
        }
    }
    return result;
}

// 作用：把一个实例的贡献并入世界体元 coord 的累加器。
// 说明：类别键为（类型、光谱 id、热属性 id）；面积与 rho 直接相加，覆盖掩码按位或
//       （同类别、以及三轴联合 unionMask），所以重叠的遮挡不会被重复计数。
void addHexContribution(HexMixAccumulator& accumulator, const ObjVoxelCoord& coord,
                        const std::vector<int>& linkIndices,
                        const RotatedHexContribution& contribution,
                        const MeshLink& prototype)
{
    HexWorldAccum& world = accumulator.cells[coord];
    world.coord = coord;
    // DEFERRED[低] Bug: 同一世界体元的多个贡献若 sampleN 不同，这里只取第一个，之后 orMask 把不同分辨率的掩膜按位 OR（像素索引含义不同），遮挡率计算错误且不报错（finalize 只校验相邻体元）；建议：sampleN 不一致时抛异常。
    if (world.sampleN == 0) world.sampleN = contribution.sampleN;
    if (world.linkIndices.empty()) world.linkIndices = linkIndices;

    auto category = std::find_if(world.categories.begin(), world.categories.end(),
        [&](const HexCategoryAccum& value) {
            return value.type == prototype.type
                && value.spectralId == prototype.spectralId
                && value.prototype.thermalId == prototype.thermalId;
        });
    if (category == world.categories.end()) {
        HexCategoryAccum value;
        value.type = prototype.type;
        value.spectralId = prototype.spectralId;
        value.prototype = prototype;
        world.categories.emplace_back(std::move(value));
        category = std::prev(world.categories.end());
    }

    category->rho += contribution.rho;
    for (int axis = 0; axis < 3; ++axis) {
        category->projectedArea[axis] += contribution.projectedArea[axis];
        orMask(category->coverMask[axis], contribution.coverMask[axis]);
        orMask(world.unionMask[axis], contribution.coverMask[axis]);
    }
}

// 作用：把累加结果落成 GPU 使用的异质体元描述符（VoxelHex）及混合材质，写入 modelio。
// 输入：accumulator（各世界体元的类别累加）、modelio（含 meshio/instanceio/voxelio）。
// 输出（副作用）：voxelio->voxelHexs 追加描述符；对应 voxellinks 写入 hexId；
//       多类别体元追加合成光谱/热属性/MeshLink/InstanceLink 并改写 voxellinks.instanceId。
// 步骤：1 按坐标排序（确定性）；2 可选读取 HEX LOD 表（环境变量 STREAM_ENGINE_HEX_LOD_TABLE）；
//       3 逐体元计算三轴覆盖、rho、消光系数 CI 与邻居间隙相关量；
//       4 多类别体元取贡献最大的两类，按 1/1024 量化权重合成光谱与热属性。
// 说明：体元边长须各向同性（stepsize_surface == stepsize_height）。
template <typename ModelIO>
void finalizeHexMixtures(HexMixAccumulator& accumulator,
                         const std::shared_ptr<ModelIO>& modelio)
{
    if (accumulator.cells.empty()) return;
    auto& meshio = modelio->m_meshio;
    auto& instanceio = modelio->m_instanceio;
    auto& voxelio = modelio->m_voxelio;
    const std::size_t baseMaterialCount = meshio->spectralNames.size();
    const std::size_t sensorBands = baseMaterialCount > 0
        ? meshio->spectrals.size() / baseMaterialCount : 0U;
    const std::size_t fixedBands = baseMaterialCount > 0
        ? meshio->fixedSpectrals.size() / baseMaterialCount : 0U;

    // 步骤 1：unordered_map 遍历顺序不确定，按体元坐标排序后处理，保证输出可复现。
    std::vector<HexWorldAccum*> ordered;
    ordered.reserve(accumulator.cells.size());
    for (auto& entry : accumulator.cells) ordered.push_back(&entry.second);
    std::sort(ordered.begin(), ordered.end(), [](const auto* left, const auto* right) {
        if (left->coord.x != right->coord.x) return left->coord.x < right->coord.x;
        if (left->coord.y != right->coord.y) return left->coord.y < right->coord.y;
        return left->coord.z < right->coord.z;
    });

    // 统计量：含多个类别、需要合成材质的世界体元个数（最后打印）。
    std::size_t mixedCategoryCells = 0;
    // VoxelEB has 2002 fixed bands. Quantising the two-class weight permits
    // identical mixtures to share one material instead of duplicating a full
    // spectrum for every world voxel.
    std::map<std::tuple<int, int, int, int, int>, std::pair<int, int>> compositeCache;

    // Optional HEX mipmap hierarchy.  Each table contains all levels for
    // every parent voxel; level 0 is 1^3 and each following level doubles.
    // 步骤 2：可选读取 LOD 表。文件格式 HEX_LOD_V1：
    //   头：magic、parentSize（须等于体元边长）、levelCount（1..6）、rootCount；
    //   然后 levelCount 个每边细分数 n（首层 1，之后每层翻倍，≤32）；
    //   然后每个根体元：坐标 x y z，及 Σ n³ 个细胞，每个细胞 4 个非负数 {ax,ay,az,rho}。
    //   根体元数必须与场景中的异质体元数一致；总条目数需小于 1600 万（GPU 索引容量）。
    std::map<std::tuple<int, int, int>, std::vector<hexprojection::Cell>> hierarchy;
    std::vector<int> lodDivisions;
    if (const char* path = stream_engine::environment("STREAM_ENGINE_HEX_LOD_TABLE")) {
        std::ifstream input(path);
        std::string magic;
        float parentSize = 0.0f;
        int levelCount = 0;
        int rootCount = 0;
        if (!(input >> magic >> parentSize >> levelCount >> rootCount) ||
            magic != "HEX_LOD_V1" || !std::isfinite(parentSize) ||
            parentSize <= 0.0f || levelCount < 1 || levelCount > 6 ||
            rootCount < 1 || rootCount > 100000) {
            throw std::runtime_error("Invalid HEX_LOD_V1 header");
        }
        if (std::abs(parentSize - modelio->stepsize_surface) > 1.0e-5f ||
            std::abs(parentSize - modelio->stepsize_height) > 1.0e-5f) {
            throw std::runtime_error("HEX LOD parent size must match cubic voxels");
        }
        std::size_t entryCount = 0;
        for (int level = 0; level < levelCount; ++level) {
            int n = 0;
            if (!(input >> n) || n < 1 || n > 32 ||
                (level == 0 && n != 1) ||
                (level > 0 && n != 2 * lodDivisions.back())) {
                throw std::runtime_error("HEX LOD subdivisions must double from 1");
            }
            lodDivisions.push_back(n);
            entryCount += static_cast<std::size_t>(n) * n * n;
        }
        if (entryCount * static_cast<std::size_t>(rootCount) >= 16000000U) {
            throw std::runtime_error("HEX LOD table exceeds GPU index capacity");
        }
        for (int root = 0; root < rootCount; ++root) {
            int x = 0, y = 0, z = 0;
            if (!(input >> x >> y >> z)) {
                throw std::runtime_error("Missing HEX LOD root coordinate");
            }
            std::vector<hexprojection::Cell> values(entryCount);
            for (auto& cell : values) {
                for (float& value : cell) {
                    if (!(input >> value) || !std::isfinite(value) || value < 0.0f) {
                        throw std::runtime_error("Invalid HEX LOD cell");
                    }
                }
            }
            if (!hierarchy.emplace(std::make_tuple(x, y, z), std::move(values)).second) {
                throw std::runtime_error("Duplicate HEX LOD root coordinate");
            }
        }
        std::string trailing;
        if (input >> trailing) throw std::runtime_error("Unexpected HEX LOD data");
        if (hierarchy.size() != ordered.size()) {
            throw std::runtime_error("HEX LOD root count does not match scene");
        }
    }
    // 环境变量 STREAM_ENGINE_HEX_CONE 目前只支持 "lod"，且必须同时提供 LOD 表。
    if (const char* cone = stream_engine::environment("STREAM_ENGINE_HEX_CONE")) {
        if (std::string(cone) != "lod") {
            throw std::runtime_error("STREAM_ENGINE_HEX_CONE currently supports lod");
        }
        if (hierarchy.empty()) {
            throw std::runtime_error(
                "STREAM_ENGINE_HEX_CONE=lod requires STREAM_ENGINE_HEX_LOD_TABLE");
        }
    }
    // 步骤 3：逐世界体元生成描述符。
    for (HexWorldAccum* world : ordered) {
        if (world->categories.empty() || world->linkIndices.empty()) continue;
        const double pixelCount = static_cast<double>(world->sampleN) * world->sampleN;
        std::array<double, 3> totalCover{{0.0, 0.0, 0.0}};
        std::array<double, 3> totalProjected{{0.0, 0.0, 0.0}};
        // 3a：按轴统计联合覆盖率 totalCover（像素占比）、各类别覆盖率与投影面积；
        //     类别的“光学贡献”= 联合覆盖 × 该类别覆盖占各类别覆盖之和的比例（三轴累加），
        //     用于后面混合多类别的光谱权重。
        std::vector<double> opticalContribution(world->categories.size(), 0.0);
        double rho = 0.0;

        for (int axis = 0; axis < 3; ++axis) {
            totalCover[axis] = pixelCount > 0.0
                ? static_cast<double>(maskPopulation(world->unionMask[axis])) / pixelCount
                : 0.0;
            double rawCoverSum = 0.0;
            std::vector<double> categoryCover(world->categories.size(), 0.0);
            for (std::size_t categoryIndex = 0;
                 categoryIndex < world->categories.size(); ++categoryIndex) {
                HexCategoryAccum& category = world->categories[categoryIndex];
                categoryCover[categoryIndex] = pixelCount > 0.0
                    ? static_cast<double>(maskPopulation(category.coverMask[axis])) / pixelCount
                    : 0.0;
                rawCoverSum += categoryCover[categoryIndex];
                totalProjected[axis] += category.projectedArea[axis];
            }
            if (rawCoverSum > 1.0e-12) {
                for (std::size_t categoryIndex = 0;
                     categoryIndex < world->categories.size(); ++categoryIndex) {
                    // 先保留实际联合遮挡，再按类别独立遮挡比例分配。
                    opticalContribution[categoryIndex] += totalCover[axis]
                        * categoryCover[categoryIndex] / rawCoverSum;
                }
            }
        }
        for (const HexCategoryAccum& category : world->categories) rho += category.rho;

        // 3b：消光系数 CI 初值（Beer–Lambert：-ln(间隙)/投影面积，间隙下限 0.5/像素数 以避免 log(0)）。
        //     model=10 表示单尺度混合 HEX；各类别的 rho 求和后取非负值，乘以方向加权的轴系数得到消光系数。
        //     未使用 LOD 表时 CI 随后由 hexneighbors::axisQ 重新计算覆盖。
        VoxelHex mixed{};
        mixed.model = 10;
        mixed.rho = static_cast<float>(std::max(rho, 0.0));
        float* ci[3] = {&mixed.ax, &mixed.ay, &mixed.az};
        for (int axis = 0; axis < 3; ++axis) {
            float value = 1.0f;
            if (totalProjected[axis] > 1.0e-12 && totalCover[axis] > 0.0) {
                const double minimumGap = pixelCount > 0.0 ? 0.5 / pixelCount : 1.0e-6;
                const double gap = std::max(1.0 - totalCover[axis], minimumGap);
                value = static_cast<float>(std::max(
                    -std::log(gap) / totalProjected[axis], 0.0));
            }
            *ci[axis] = value;
        }

        // Use the same discrete projection that produced the masks for the
        // current-scale descriptor, then retain pairwise gap correlation at
        // each of the six voxel faces.
        // 3c：无 LOD 表时：用位掩码计算沿轴消光系数 axisQ，并对六个面各求与相邻体元的间隙
        //     相关量 beta，写入 children 的前两行（face = axis*2+sign，存于 children[face/3][face%3]）；
        //     相邻体元的采样分辨率 sampleN 必须一致，否则抛异常。
        const float cellSize = modelio->stepsize_surface;
        if (std::abs(cellSize - modelio->stepsize_height) > 1.0e-5f) {
            throw std::runtime_error("Heterogeneous HEX requires cubic voxels");
        }
        if (hierarchy.empty()) {
            for (int axis = 0; axis < 3; ++axis) {
                *ci[axis] = hexneighbors::axisQ(
                    1.0 - totalCover[axis], rho, cellSize,
                    static_cast<std::size_t>(pixelCount));
            }
            for (int axis = 0; axis < 3; ++axis) {
                for (int sign = 0; sign < 2; ++sign) {
                    ObjVoxelCoord neighbour = world->coord;
                    if (axis == 0) neighbour.x += sign != 0 ? 1 : -1;
                    if (axis == 1) neighbour.y += sign != 0 ? 1 : -1;
                    if (axis == 2) neighbour.z += sign != 0 ? 1 : -1;
                    const auto found = accumulator.cells.find(neighbour);
                    float correlation = 0.0f;
                    if (found != accumulator.cells.end()) {
                        if (found->second.sampleN != world->sampleN) {
                            throw std::runtime_error(
                                "Neighbour HEX projection resolutions differ");
                        }
                        correlation = hexneighbors::beta(
                            world->unionMask[axis], found->second.unionMask[axis],
                            static_cast<std::size_t>(pixelCount));
                    }
                    const int face = axis * 2 + sign;
                    mixed.children[face / 3][face % 3] = correlation;
                }
            }
        }

        // 3d：登记描述符；之后有 LOD 表时把它改写为 LOD 根节点并追加各层子节点。
        const int hexId = static_cast<int>(voxelio->voxelHexs.size());
        voxelio->voxelHexs.emplace_back(mixed);

        if (!hierarchy.empty()) {
            const auto found = hierarchy.find(std::make_tuple(
                world->coord.x, world->coord.y, world->coord.z));
            if (found == hierarchy.end()) {
                throw std::runtime_error("HEX LOD table missing parent voxel");
            }
            // LOD 根节点（model=5）：b 为总层数，a=b−1 为最细层索引，供 ResolveHierarchyTransmission 限定最大深度；
            // 各层子细胞为 model=6 的节点，ax/ay/az/rho 取自 LOD 表；
            // 六个面的 beta 存于 children[6]、children[7]（由 overlapLogRatio 用最细层网格计算）。
            auto& root = voxelio->voxelHexs[hexId];
            root.model = 5;
            root.a = static_cast<float>(lodDivisions.size() - 1);
            root.b = static_cast<float>(lodDivisions.size());
            root.c = -1.0f;

            const auto& values = found->second;
            const int finest = lodDivisions.back();
            const std::size_t fineOffset = values.size() -
                static_cast<std::size_t>(finest) * finest * finest;
            const std::vector<hexprojection::Cell> fine(
                values.begin() + static_cast<std::ptrdiff_t>(fineOffset),
                values.end());
            // Level 0 of every table is the 1^3 parent itself (validated on
            // load), so the root descriptor uses it rather than one corner
            // cell of the finest level; aeresist LAI and escape extinction
            // read these root values.
            if (!values.empty()) {
                root.ax = values.front()[0];
                root.ay = values.front()[1];
                root.az = values.front()[2];
                root.rho = values.front()[3];
            }

            // Keep the six face beta values in metadata slots 6 and 7;
            // hierarchy levels are limited to six so these slots stay free.
            root.children[6][3] = 1.0f;
            for (int axis = 0; axis < 3; ++axis) {
                for (int sign = 0; sign < 2; ++sign) {
                    ObjVoxelCoord neighbour = world->coord;
                    if (axis == 0) neighbour.x += sign != 0 ? 1 : -1;
                    if (axis == 1) neighbour.y += sign != 0 ? 1 : -1;
                    if (axis == 2) neighbour.z += sign != 0 ? 1 : -1;
                    float correlation = 0.0f;
                    const auto neighbourFound = hierarchy.find(std::make_tuple(
                        neighbour.x, neighbour.y, neighbour.z));
                    if (neighbourFound != hierarchy.end()) {
                        const auto& neighbourValues = neighbourFound->second;
                        const std::size_t neighbourOffset = neighbourValues.size() -
                            static_cast<std::size_t>(finest) * finest * finest;
                        const std::vector<hexprojection::Cell> neighbourFine(
                            neighbourValues.begin() +
                                static_cast<std::ptrdiff_t>(neighbourOffset),
                            neighbourValues.end());
                        correlation = hexprojection::overlapLogRatio(
                            fine, neighbourFine, finest, axis, cellSize);
                    }
                    const int face = axis * 2 + sign;
                    root.children[6 + face / 3][face % 3] = correlation;
                }
            }

            // 逐层写子节点：children[level] = {该层首节点的下标, 每边细分数 n, 1/n, 0}。
            std::size_t source = 0;
            for (std::size_t level = 0; level < lodDivisions.size(); ++level) {
                const int n = lodDivisions[level];
                // Appending child nodes can reallocate voxelHexs; reindex the root.
                voxelio->voxelHexs[hexId].children[level] = {
                    static_cast<float>(voxelio->voxelHexs.size()),
                    static_cast<float>(n), 1.0f / static_cast<float>(n), 0.0f};
                for (int cell = 0; cell < n * n * n; ++cell) {
                    const auto& value = values[source++];
                    VoxelHex node{};
                    node.model = 6;
                    node.ax = value[0];
                    node.ay = value[1];
                    node.az = value[2];
                    node.rho = value[3];
                    voxelio->voxelHexs.emplace_back(node);
                }
            }
        }
        // 把描述符 id 回写给该世界体元对应的体元链接（越界下标忽略）。
        for (int linkIndex : world->linkIndices) {
            if (linkIndex >= 0
                && linkIndex < static_cast<int>(voxelio->voxellinks.size())) {
                voxelio->voxellinks[linkIndex].hexId = hexId;
            }
        }

        // 步骤 4：多类别体元合成材质。单类别无需合成；以下只保留贡献最大的两个类别。
        // 4a：优先使用光学贡献；其和≈0 时退回投影面积，仍≈0 则等权。
        if (world->categories.size() == 1U || sensorBands == 0U) continue;
        ++mixedCategoryCells;
        double contributionSum = 0.0;
        for (double value : opticalContribution) contributionSum += value;
        if (contributionSum <= 1.0e-12) {
            for (std::size_t i = 0; i < world->categories.size(); ++i) {
                opticalContribution[i] = std::accumulate(
                    world->categories[i].projectedArea.begin(),
                    world->categories[i].projectedArea.end(), 0.0);
                contributionSum += opticalContribution[i];
            }
        }
        if (contributionSum <= 1.0e-12) {
            std::fill(opticalContribution.begin(), opticalContribution.end(), 1.0);
            contributionSum = static_cast<double>(opticalContribution.size());
        }

        // 4b：取贡献最大的两类（stable_sort 保证并列时顺序稳定），主类权重量化为 n/1024，
        //     副类为 1024-n；单类时副类即主类。
        std::vector<std::size_t> retained(world->categories.size());
        std::iota(retained.begin(), retained.end(), 0U);
        std::stable_sort(retained.begin(), retained.end(),
            [&](std::size_t left, std::size_t right) {
                return opticalContribution[left] > opticalContribution[right];
            });
        if (retained.size() > 2U) retained.resize(2U);
        contributionSum = 0.0;
        for (std::size_t index : retained) {
            contributionSum += opticalContribution[index];
        }
        if (contributionSum <= 1.0e-12) {
            contributionSum = static_cast<double>(retained.size());
            for (std::size_t index : retained) opticalContribution[index] = 1.0;
        }
        const std::size_t dominant = retained.front();
        const std::size_t secondary = retained.size() > 1U ? retained[1] : retained[0];
        const int firstWeight = std::clamp(static_cast<int>(std::lround(
            opticalContribution[dominant] / contributionSum * 1024.0)), 0, 1024);
        opticalContribution[dominant] = static_cast<double>(firstWeight);
        opticalContribution[secondary] = static_cast<double>(1024 - firstWeight);
        contributionSum = 1024.0;
        // 4c：相同（主/副光谱、主/副热属性、量化权重）的混合共用一个合成材质，避免为每个世界体元
        //     复制一整条光谱。
        const auto cacheKey = std::make_tuple(
            world->categories[dominant].spectralId,
            world->categories[secondary].spectralId,
            world->categories[dominant].prototype.thermalId,
            world->categories[secondary].prototype.thermalId,
            firstWeight);
        auto cached = compositeCache.find(cacheKey);
        int compositeSpectralId = -1;
        int compositeThermalId = -1;
        if (cached != compositeCache.end()) {
            compositeSpectralId = cached->second.first;
            compositeThermalId = cached->second.second;
        } else {
            // 4d：按权重混合各波段的反射率/透射率；反射率限幅 [0,1]，透射率限幅 [0,1-反射率]
            //     以保证能量守恒。随后对固定波段 fixedSpectrals 做同样处理。
            compositeSpectralId = static_cast<int>(
                meshio->spectrals.size() / sensorBands);
            for (std::size_t band = 0; band < sensorBands; ++band) {
                double reflectance = 0.0, transmittance = 0.0;
                for (std::size_t i : retained) {
                    const std::size_t source = static_cast<std::size_t>(
                        world->categories[i].spectralId) * sensorBands + band;
                    if (source >= meshio->spectrals.size()) continue;
                    const double weight = opticalContribution[i] / contributionSum;
                    reflectance += weight * meshio->spectrals[source].reflectance;
                    transmittance += weight * meshio->spectrals[source].transmittance;
                }
                const float refl = static_cast<float>(std::clamp(reflectance, 0.0, 1.0));
                const float trans = static_cast<float>(
                    std::clamp(transmittance, 0.0, 1.0 - refl));
                // DEFERRED[低] 物理: 混合材质只保留 reflectance/transmittance，specularFraction/specularRoughness 回落为默认 0/0.25，含镜面材质的体元混合后镜面分量丢失；建议：同样按权重混合镜面参数。
                meshio->spectrals.push_back(Spectral{refl, trans});
            }
            if (fixedBands > 0U) {
                for (std::size_t band = 0; band < fixedBands; ++band) {
                    double reflectance = 0.0, transmittance = 0.0;
                    for (std::size_t i : retained) {
                        const std::size_t source = static_cast<std::size_t>(
                            world->categories[i].spectralId) * fixedBands + band;
                        if (source >= meshio->fixedSpectrals.size()) continue;
                        const double weight = opticalContribution[i] / contributionSum;
                        reflectance += weight * meshio->fixedSpectrals[source].reflectance;
                        transmittance += weight * meshio->fixedSpectrals[source].transmittance;
                    }
                    const float refl = static_cast<float>(std::clamp(reflectance, 0.0, 1.0));
                    const float trans = static_cast<float>(
                        std::clamp(transmittance, 0.0, 1.0 - refl));
                    meshio->fixedSpectrals.push_back(Spectral{refl, trans});
                }
            }
            // 4e：混合热属性（向阳/背阴温度）；只有至少一个类别有有效热属性时才创建。
            if (!meshio->thermals.empty()) {
                double sunlit = 0.0, shaded = 0.0, thermalWeight = 0.0;
                for (std::size_t i : retained) {
                    const int thermalId = world->categories[i].prototype.thermalId;
                    if (thermalId < 0
                        || thermalId >= static_cast<int>(meshio->thermals.size())) continue;
                    const double weight = opticalContribution[i] / contributionSum;
                    // DEFERRED[低] 物理: 混合体元温度按面积权重对温度做线性平均，而热红外辐射与 T^4 成正比，温差大时（如 300 K 叶片 + 330 K 屋顶）等效亮温被低估约 0.5–1 K；建议：按 εσT^4 加权后再反算温度。
                    sunlit += weight * meshio->thermals[thermalId].sunlitTemperature;
                    shaded += weight * meshio->thermals[thermalId].shadedTemperature;
                    thermalWeight += weight;
                }
                if (thermalWeight > 1.0e-12) {
                    compositeThermalId = static_cast<int>(meshio->thermals.size());
                    meshio->thermals.push_back(Thermal{
                        static_cast<float>(sunlit / thermalWeight),
                        static_cast<float>(shaded / thermalWeight)});
                }
            }
            compositeCache.emplace(cacheKey,
                                   std::make_pair(compositeSpectralId,
                                                  compositeThermalId));
        }

        // 4f：以主类为模板创建合成 MeshLink 与 InstanceLink，并把体元链接改指向合成实例。
        MeshLink composite = world->categories[dominant].prototype;
        composite.spectralId = compositeSpectralId;
        if (compositeThermalId >= 0) {
            composite.thermalId = compositeThermalId;
        }
        const int compositeMeshId = static_cast<int>(meshio->meshLinks.size());
        meshio->meshLinks.emplace_back(composite);
        const int compositeInstanceId = static_cast<int>(instanceio->instanceLinks.size());
        InstanceLink link{};
        link.meshId = compositeMeshId;
        instanceio->instanceLinks.emplace_back(link);
        for (int linkIndex : world->linkIndices) {
            if (linkIndex >= 0
                && linkIndex < static_cast<int>(voxelio->voxellinks.size())) {
                voxelio->voxellinks[linkIndex].instanceId = compositeInstanceId;
            }
        }
    }

    // 汇总日志：世界体元数、混合类别体元数、共享的混合材质数、描述符总数。
    std::cout << "Heterogeneous voxel merge: cells=" << ordered.size()
              << " mixed-categories=" << mixedCategoryCells
              << " shared-mixtures=" << compositeCache.size()
              << " descriptors=" << voxelio->voxelHexs.size() << std::endl;
}

// 作用：把一个 OBJ 实体（PrimEntity）体元化并按放置点写入体元场景（VoxelRT/VoxelEB 共用）。
// 输入：entity（OBJ 文件、网格名、类型、光谱/热/冠层绑定、放置点/缩放/旋转）、
//       nanoBuilder（NanoVDB 体元索引）、modelio、background（DEM 地形）、
//       mixAccumulator（非空时累加异质体元贡献）。
// 输出：true；副作用——meshio 追加代理网格与 MeshLink，instanceio 追加实例，
//       voxelio 追加 VoxelLink，NanoVDB 写入“世界格 → VoxelLink 下标”。
// 坐标：OBJ、体元、Three.js 一致为 +X 北、+Y 上、+Z 东；位置文件的 (x,y,z) 为
//       (北, 东, 高)，对应体元 (x, z, y)。
// 步骤：1 读 OBJ、按属性网格体元化；2 可选提取异质体元；3 登记网格与链接；
//       4 逐放置点用逆映射填世界格；5 为旋转/缩放放置点重建世界对齐代理网格。
template <typename ModelIO>
bool createObjFilledVoxels(Scene* scene, PrimEntity& entity,
                           nanovdb::GridBuilder<int32_t>& nanoBuilder,
                           std::shared_ptr<ModelIO>& modelio,
                           const Background& background,
                           HexMixAccumulator* mixAccumulator)
{
    // DEFERRED[中] 安全: entity.objFile 为窄字符 std::string，std::filesystem::exists/ObjLoader 在 Windows 上按 ANSI 代码页解释；main 又设置 GDAL_FILENAME_IS_UTF8=NO，若前端写入的 JSON 路径为 UTF-8，含中文的 OBJ 路径在此处报“Cannot open”；建议：全链路用 std::filesystem::u8path / wstring 传递路径。
    if (!std::filesystem::exists(entity.objFile)) {
        throw std::runtime_error("Cannot open OBJ for voxelization: " + entity.objFile);
    }

    ObjLoader objLoader;
    objLoader.loadModel(entity.objFile);
    if (objLoader.m_objmesh.indices.empty()) {
        throw std::runtime_error("OBJ has no triangles for voxelization: " + entity.objFile);
    }

    // 步骤 1：属性网格（propertyMesh）划分。meshNames 多于 1 个时每个名字是独立网格，各自绑定
    // 光谱/热/冠层；否则使用整份 OBJ。单绑定建筑有两个属性槽，但放置时 voxelMeshCount=1，只遍历第 0 槽。
    const bool separateMeshes = entity.meshNames.size() > 1U;
    const bool legacyBuildingFaces = !separateMeshes
        && entity.type == Type::BUILDING;
    const size_t propertyMeshCount = separateMeshes
        ? entity.meshNames.size() : legacyBuildingFaces ? 2U : 1U;

    VoxelDesigner designer;
    std::vector<PrimMesh> propertyMeshes(propertyMeshCount);
    std::vector<std::vector<float>> propertyLeafDensities(propertyMeshCount);
    std::vector<std::vector<glm::vec3>> propertyNormals(propertyMeshCount);
    std::vector<bool> propertyOpaque(propertyMeshCount, false);
    std::vector<bool> propertyGround(propertyMeshCount, false);
    size_t totalActive = 0;
    // Load the property meshes first so building normals can be oriented
    // against the closed shell formed by all building meshes of this OBJ
    // (walls alone have no roof to close them).
    std::vector<ObjMesh> sourceMeshes(propertyMeshCount);
    std::vector<const ObjMesh*> buildingShell;
    for (size_t meshIndex = 0; meshIndex < propertyMeshCount; ++meshIndex) {
        // DEFERRED[低] 性能: 每个属性网格都先整份复制 objLoader.m_objmesh，separateMeshes 时又用 loadMesh 重新解析整个 OBJ 文件，N 个网格即解析 N+1 次、复制 N 次；百万面 OBJ 时耗时与内存都显著放大（下方 source.scene = completeScene 也是逐网格整份复制）；建议：一次解析按对象名分组，只在需要时引用而非复制。
        if (separateMeshes) {
            ObjLoader meshLoader;
            meshLoader.loadMesh(entity.objFile, entity.meshNames[meshIndex], true);
            sourceMeshes[meshIndex] = std::move(meshLoader.m_objmesh);
        } else {
            sourceMeshes[meshIndex] = objLoader.m_objmesh;
        }
        const Type propertyType = meshIndex < entity.types.size() ? entity.types[meshIndex] : entity.type;
        if (propertyType == Type::BUILDING && !sourceMeshes[meshIndex].indices.empty()
            && (separateMeshes || buildingShell.empty()))
            buildingShell.push_back(&sourceMeshes[meshIndex]);
    }
    // 所有建筑网格合成一个封闭实体索引，用于统一表面法向朝外（墙体单独时没有屋顶封闭）。
    const SolidClosureIndex buildingClosure(buildingShell, 1.0f / modelio->stepsize_surface);
    for (size_t meshIndex = 0; meshIndex < propertyMeshCount; ++meshIndex) {
        const ObjMesh& sourceMesh = sourceMeshes[meshIndex];
        if (sourceMesh.indices.empty()) continue;

        // 逐属性网格体元化：建筑/土壤/水体为不透明（输出面元法向）；土壤与水体为“地面”。
        // 只有建筑使用封闭实体索引定向法向。
        size_t rejectedVoxelCount = 0;
        const Type propertyType = meshIndex < entity.types.size() ? entity.types[meshIndex] : entity.type;
        const bool opaque = propertyType == Type::BUILDING || propertyType == Type::SOIL || propertyType == Type::WATER;
        propertyOpaque[meshIndex] = opaque;
        propertyGround[meshIndex] = propertyType == Type::SOIL || propertyType == Type::WATER;
        const std::vector<glm::ivec3> activeXYZ = voxelizeObjSurface(
            sourceMesh, modelio->stepsize_surface,
            entity.voxelFillThreshold, rejectedVoxelCount,
            &propertyLeafDensities[meshIndex],
            opaque ? &propertyNormals[meshIndex] : nullptr,
            propertyType == Type::BUILDING ? &buildingClosure : nullptr);
        propertyMeshes[meshIndex] = designer.createTriVoxels(activeXYZ, opaque);
        totalActive += activeXYZ.size();
        std::cout << "OBJ mesh voxelization: " << entity.objFile
                  << " mesh=" << (separateMeshes ? entity.meshNames[meshIndex] : "all")
                  << " triangles=" << sourceMesh.indices.size() / 3
                  << " active=" << activeXYZ.size()
                  << " rejected=" << rejectedVoxelCount
                  << " threshold=" << entity.voxelFillThreshold << std::endl;
    }
    if (totalActive == 0U) {
        throw std::runtime_error("Configured OBJ meshes have no voxelizable triangles: "
                                 + entity.objFile);
    }

    // Do not pass meshes that became empty after fill-threshold filtering to
    // Vulkan. Empty vertex/index buffers are not valid acceleration-structure
    // inputs on all drivers.
    std::vector<size_t> activeMeshIndices;
    activeMeshIndices.reserve(propertyMeshCount);
    for (size_t meshIndex = 0; meshIndex < propertyMeshCount; ++meshIndex) {
        if (!propertyMeshes[meshIndex].voxelIds.empty()) {
            activeMeshIndices.emplace_back(meshIndex);
        } else {
            std::cout << "OBJ mesh skipped after voxelization: "
                      << (separateMeshes ? entity.meshNames[meshIndex] : "all")
                      << std::endl;
        }
    }

    // 步骤 2：异质性体元（HEX）提取。读取完整 OBJ 的面元，按网格名切出各属性网格的三角形，
    // 用 hexvoxel::compute 得到每个体元的三轴投影与覆盖掩码；lookup 为扁平格下标 → 结果下标。
    // 提取失败只打印错误，退回均质体元。
    struct HexMeshSource {
        hexvoxel::HexScene scene;
        hexvoxel::HexResult result;
        std::vector<int> lookup;
        bool ready{false};
    };
    std::vector<HexMeshSource> hexSources(propertyMeshCount);
    if (modelio->heterogeneousVoxel) {
        std::string error;
        hexvoxel::HexScene completeScene;
        if (hexvoxel::loadObj(entity.objFile, modelio->stepsize_surface,
                              completeScene, &error)) {
            for (size_t meshIndex = 0; meshIndex < propertyMeshCount; ++meshIndex) {
                if (propertyMeshes[meshIndex].voxelIds.empty()) continue;
                HexMeshSource& source = hexSources[meshIndex];
                source.scene = completeScene;
                if (separateMeshes) {
                    const std::string& meshName = entity.meshNames[meshIndex];
                    source.scene.tris.clear();
                    bool closed = true;
                    for (const hexvoxel::ObjInfo& object : completeScene.objects) {
                        if (object.name != meshName) continue;
                        if (static_cast<size_t>(object.triOffset) + object.triCount >
                            completeScene.tris.size())
                            throw std::runtime_error(
                                "OBJ object table out of range in " + entity.objFile);
                        const auto first = completeScene.tris.begin()
                            + object.triOffset;
                        source.scene.tris.insert(source.scene.tris.end(), first,
                                                 first + object.triCount);
                        closed = closed && object.closed;
                    }
                    if (source.scene.tris.empty()) {
                        std::cerr << "Heterogeneous Mesh '" << meshName
                                  << "' not found in " << entity.objFile << std::endl;
                        continue;
                    }
                    source.scene.objects = {{
                        meshName, closed, 0,
                        static_cast<std::uint32_t>(source.scene.tris.size())}};
                }

                hexvoxel::HexConfig config;
                source.result = hexvoxel::compute(
                    source.scene, config, nullptr, 0, nullptr);
                const long long cellCount =
                    static_cast<long long>(source.result.gridX)
                    * source.result.gridY * source.result.gridZ;
                source.lookup.assign(
                    static_cast<size_t>(std::max(0LL, cellCount)), -1);
                for (size_t index = 0; index < source.result.voxels.size(); ++index) {
                    const auto& voxel = source.result.voxels[index];
                    const long long flat =
                        (static_cast<long long>(voxel.iz) * source.result.gridY
                            + voxel.iy) * source.result.gridX + voxel.ix;
                    if (flat >= 0 && flat < cellCount) {
                        source.lookup[static_cast<size_t>(flat)] =
                            static_cast<int>(index);
                    }
                }
                source.ready = true;
                std::cout << "Heterogeneous Mesh voxels: "
                          << (separateMeshes ? entity.meshNames[meshIndex] : "all")
                          << " grid=" << source.result.gridX << "x"
                          << source.result.gridY << "x" << source.result.gridZ
                          << " active=" << source.result.voxels.size()
                          << " mean-density=" << source.result.meanRhoAll
                          << " time=" << source.result.computeMs << " ms" << std::endl;
            }
        } else {
            std::cerr << "Heterogeneous voxel extraction failed: " << error << std::endl;
        }
    }

    // 作用：把属性网格 meshIndex 的局部体元 localVoxel 映射到 HEX 结果格（减去网格原点），
    //       取其投影并按实例旋转后写入 output；该格不存在或未提取则返回 false。
    auto heterogeneousContribution = [&](size_t meshIndex,
                                         const glm::ivec3& localVoxel,
                                         float rotationDegrees,
                                         RotatedHexContribution& output) -> bool {
        if (meshIndex >= hexSources.size() || !hexSources[meshIndex].ready) {
            return false;
        }
        const HexMeshSource& source = hexSources[meshIndex];
        // ObjLoader, heterogeneous extraction and Three.js now preserve the
        // same OBJ axes, so the active voxel maps directly to the source cell.
        const glm::ivec3 sourceVoxel = localVoxel;
        const long long ix = static_cast<long long>(sourceVoxel.x)
            - std::lround(source.scene.gridOrigin[0]);
        const long long iy = static_cast<long long>(sourceVoxel.y)
            - std::lround(source.scene.gridOrigin[1]);
        const long long iz = static_cast<long long>(sourceVoxel.z)
            - std::lround(source.scene.gridOrigin[2]);
        if (ix < 0 || iy < 0 || iz < 0 || ix >= source.result.gridX
            || iy >= source.result.gridY || iz >= source.result.gridZ) return false;
        const int lookup = source.lookup[static_cast<size_t>(
            (iz * source.result.gridY + iy) * source.result.gridX + ix)];
        if (lookup < 0) return false;
        output = rotateHexContribution(
            source.result.voxels[static_cast<size_t>(lookup)],
            source.result.sampleN, rotationDegrees);
        return true;
    };

    struct ReprojectedMesh {
        double scale, angle;
        int sampleN{0};
        std::vector<glm::ivec3> cells;
        std::vector<glm::vec3> normals;
        std::vector<hexvoxel::VoxelResult> surface;
    };
    // Keep the last projection per material mesh. Repeated placements with the same
    // shape transform share it, while distinct rotations do not retain an unbounded cache.
    std::vector<std::optional<ReprojectedMesh>> projectedMeshes(propertyMeshCount);
    const auto projectMesh = [&](size_t meshIndex, const voxel_placement::Transform& transform) -> const ReprojectedMesh& {
        auto& cached = projectedMeshes[meshIndex];
        if (cached && cached->scale == transform.scale && cached->angle == transform.angle) return *cached;
        cached.reset();
        const auto& source = hexSources[meshIndex];
        if (!source.ready)
            throw std::runtime_error("Could not reproject the transformed heterogeneous OBJ: " + entity.objFile);
        const auto projected = voxel_placement::transformTriangles(source.scene, transform);
        hexvoxel::HexConfig config;
        config.includeInteriors = false;
        auto raster = hexvoxel::compute(projected, config, nullptr, 0, nullptr);
        ReprojectedMesh result{transform.scale, transform.angle, raster.sampleN};
        std::unordered_map<ObjVoxelCoord, glm::vec3, ObjVoxelCoordHash> normals;
        if (propertyOpaque[meshIndex]) {
            size_t rejected = 0;
            std::vector<glm::vec3> normalValues;
            const Type type = meshIndex < entity.types.size() ? entity.types[meshIndex] : entity.type;
            const auto cells = voxelizeObjSurface(sourceMeshes[meshIndex], modelio->stepsize_surface,
                0.0f, rejected, nullptr, &normalValues, type == Type::BUILDING ? &buildingClosure : nullptr, &transform);
            normals.reserve(cells.size());
            for (size_t i = 0; i < cells.size(); ++i)
                normals.emplace(ObjVoxelCoord{cells[i].x, cells[i].y, cells[i].z}, normalValues[i]);
        }
        const glm::ivec3 origin(projected.gridOrigin[0], projected.gridOrigin[1], projected.gridOrigin[2]);
        const float threshold = std::clamp(entity.voxelFillThreshold, 0.0f, 1.0f);
        for (auto& voxel : raster.voxels) {
            const float area = voxel.hex.rho * modelio->stepsize_surface;
            if (voxel.kind != hexvoxel::VoxelKind::MIXED || area <= 1e-8f || std::min(1.0f, area) + 1e-6f < threshold) continue;
            const glm::ivec3 cell = origin + glm::ivec3(voxel.ix, voxel.iy, voxel.iz);
            result.cells.push_back(cell);
            const auto normal = normals.find(ObjVoxelCoord{cell.x, cell.y, cell.z});
            result.normals.push_back(normal == normals.end() ? glm::vec3(0) : normal->second);
            result.surface.push_back(std::move(voxel));
        }
        cached = std::move(result);
        return *cached;
    };

    auto accessor = nanoBuilder.getAccessor();
    auto& meshio = modelio->m_meshio;
    auto& instanceio = modelio->m_instanceio;
    auto& voxelio = modelio->m_voxelio;
    int& modelMeshCount = modelio->n_modelmesh;
    int& instanceCount = modelio->n_instance;
    int& voxelCount = modelio->n_voxel;

    // OBJ、体素和 Three.js 均使用 +X 北、+Y 上、+Z 东。
    // 传统的 createTriEntity 使用 X/Z/Y（Z 为高度），不能再调用
    // XYZ2XZY，否则会把 OBJ 的高度轴 Y 换到水平轴 Z。
    // 步骤 3：为每个非空属性网格登记 PrimMesh 与 MeshLink（光谱必填；热/冠层/生化属性可选，
    // 水体不设冠层；生化属性表按类型取叶片、水或土壤）。
    std::vector<int> meshIdByProperty(propertyMeshCount, -1);
    std::vector<bool> buildingSurface(propertyMeshCount, false);
    int addedMeshCount = 0;
    for (const size_t meshIndex : activeMeshIndices) {
        PrimMesh mesh = propertyMeshes[meshIndex];
        mesh.meshId = modelMeshCount + addedMeshCount;
        meshIdByProperty[meshIndex] = mesh.meshId;
        meshio->primMeshes.emplace_back(std::move(mesh));

        MeshLink link{};
        const Type meshType = meshIndex < entity.types.size()
            ? entity.types[meshIndex] : entity.type;
        link.spectralId = requiredMappedId(meshio->spectralNames,
                                   entity.spectralNames, meshIndex, "spectral");
        link.thermalId = mappedId(meshio->thermalNames,
                                  entity.thermalNames, meshIndex, "thermal");
        link.canopyId = meshType == Type::WATER ? 0 :
            mappedId(meshio->canopyNames, entity.canopyNames, meshIndex, "canopy");
        if (meshType == Type::VEGETATION) {
            link.bioId = mappedId(meshio->leafbioNames, entity.propNames, meshIndex, "leaf biochemistry");
        } else if (meshType == Type::WATER) {
            link.bioId = mappedId(meshio->watersetNames, entity.propNames, meshIndex, "water property");
        } else {
            link.bioId = mappedId(meshio->soilsetNames, entity.propNames, meshIndex, "soil property");
        }
        link.type = static_cast<int>(meshType);
        // BUILDING 也用于人、车、船和木质。只处理原始建筑对象的普通实体材质，
        // 不把异质体元或未知材质回退的 0 号表项当作普通建筑。
        buildingSurface[meshIndex] = !mixAccumulator && entity.ordinaryBuilding
            && meshType == Type::BUILDING && propertyOpaque[meshIndex]
            && meshIndex < entity.propNames.size()
            && meshio->soilsetNames.count(entity.propNames[meshIndex]) != 0
            && link.bioId >= 0 && static_cast<size_t>(link.bioId) < meshio->soilsets.size()
            && meshio->soilsets[link.bioId].thermalClass == 0;
        meshio->meshLinks.emplace_back(link);
        ++addedMeshCount;
    }

    if (entity.isdisFromFile) {
        // 放置点来自文件时，覆盖实体上的位置/缩放/旋转。
        const auto records = Utils::readPositionFile(entity.distributefile);
        entity.primDistributions.resize(records.size());
        entity.scales.resize(records.size());
        entity.rotations.resize(records.size());
        for (size_t index = 0; index < records.size(); ++index) {
            entity.primDistributions[index] = glm::vec3(records[index].x, records[index].y, records[index].z);
            entity.scales[index] = records[index].scale;
            entity.rotations[index] = records[index].rotation;
        }
    }

    // Placed instances map world cells back into the object's voxelization
    // (inverse mapping): a rotated or scaled object fills every cell it
    // covers instead of scattering its unit-scale voxels with gaps.
    // 步骤 4 准备：每个属性网格建“局部体元坐标 → 局部下标”表及局部包围盒。
    std::vector<std::unordered_map<ObjVoxelCoord, size_t, ObjVoxelCoordHash>>
        localVoxelLookup(propertyMeshCount);
    std::vector<std::pair<glm::vec3, glm::vec3>> localBounds(propertyMeshCount);
    for (size_t meshIndex = 0; meshIndex < propertyMeshCount; ++meshIndex) {
        const auto& voxelIds = propertyMeshes[meshIndex].voxelIds;
        if (voxelIds.empty()) continue;
        glm::vec3 lower(std::numeric_limits<float>::max());
        glm::vec3 upper(std::numeric_limits<float>::lowest());
        auto& lookup = localVoxelLookup[meshIndex];
        lookup.reserve(voxelIds.size());
        for (size_t localIndex = 0; localIndex < voxelIds.size(); ++localIndex) {
            const glm::vec3 voxel = voxelIds[localIndex];
            lookup.emplace(ObjVoxelCoord{static_cast<int>(std::floor(voxel.x)),
                                         static_cast<int>(std::floor(voxel.y)),
                                         static_cast<int>(std::floor(voxel.z))},
                           localIndex);
            lower = glm::min(lower, voxel);
            upper = glm::max(upper, voxel + glm::vec3(1.0f));
        }
        localBounds[meshIndex] = {lower, upper};
    }

    // sceneHalf：场景水平半尺寸（体元数，四舍五入），实例变换平移 -sceneHalf 使场景中心在原点；
    // sceneVoxelHeight：场景高度方向的体元层数，用于越界裁剪。
    const glm::ivec3 sceneHalf{
        static_cast<int>(std::floor(modelio->voxelSize_XZY.x / 2.0f + 0.5f)),
        0,
        static_cast<int>(std::floor(modelio->voxelSize_XZY.z / 2.0f + 0.5f))};
    const int sceneVoxelHeight = std::max(1, static_cast<int>(std::ceil(
        modelio->sceneSize_XYZ.z / std::max(0.01f, modelio->stepsize_surface))));
    // DEFERRED[低] 数值: OBJ 体元化在竖直方向一律使用 stepsize_surface（高度上限、gridShift.y、地形高度），未检查 stepsize_height 是否相同；二者不等时 OBJ 体元的高度层与背景/基元体元的层号错位（异质路径才检查立方体元）；建议：入口处断言 stepsize_surface==stepsize_height 或分别按轴换算。

    // Rotated or scaled placements fill world cells by inverse mapping, so
    // the object's local proxy geometry (cube faces / mid planes of the local
    // voxels) transformed by the instance matrix would not coincide with the
    // cells that hold the data: rays could slip between a rotated proxy and
    // the staircase of world cells (through walls) or hit two proxies in one
    // cell. Their proxies are rebuilt from the filled world cells instead,
    // one axis-aligned mesh per property mesh with a pure translation; the
    // per-placement instances keep their ids for the voxel links but carry no
    // geometry (meshId -1, skipped by the TLAS). Unrotated, unscaled
    // placements keep the shared local mesh unchanged.
    std::vector<std::unordered_set<ObjVoxelCoord, ObjVoxelCoordHash>> worldProxyCells(
        propertyMeshCount);
    std::vector<std::vector<glm::ivec3>> worldProxyOrder(propertyMeshCount);
    size_t worldProxyPlacements = 0;

    // 步骤 4：逐放置点（placement）处理。gridShift 为放置点所在世界格（x=北、y=高度+地形抬升、
    // z=东）；地形抬升取放置点处 DEM 相对高度并取整到体元数。
    for (size_t placementIndex = 0;
         placementIndex < entity.primDistributions.size(); ++placementIndex) {
        const glm::vec3 placement = entity.primDistributions[placementIndex];
        const float scaleValue = placementIndex < entity.scales.size()
            ? entity.scales[placementIndex] : 1.0f;
        const voxel_placement::Transform placementTransform(scaleValue, placementIndex < entity.rotations.size()
            ? entity.rotations[placementIndex] : 0.0f);
        const float rotationValue = static_cast<float>(placementTransform.angle);
        const int terrainHeight = static_cast<int>(std::round(
            demHeightAboveMinimum(background, placement.x, placement.y) /
            modelio->stepsize_surface));
        const glm::ivec3 gridShift{
            static_cast<int>(std::floor(placement.x / modelio->stepsize_surface)),
            static_cast<int>(std::floor(placement.z / modelio->stepsize_surface)) + terrainHeight,
            static_cast<int>(std::floor(placement.y / modelio->stepsize_surface))};

        // 实例变换 = 平移 × 绕 y 轴旋转（-rotation 度，与 createObjScene 一致）× 均匀缩放。
        // 旋转或缩放过的放置点（worldAlignedProxy）不使用共享的局部代理网格（meshId=-1）。
        const glm::mat4 unit(1.0f);
        glm::mat4 rotation = unit;
        rotation[0][0] = rotation[2][2] = static_cast<float>(placementTransform.cosine);
        rotation[0][2] = static_cast<float>(placementTransform.sine);
        rotation[2][0] = -rotation[0][2];
        const glm::mat4 scale = glm::scale(unit, glm::vec3(scaleValue));
        const glm::mat4 objectTransform =
            glm::translate(unit, glm::vec3(gridShift - sceneHalf)) *
            rotation * scale;
        const bool worldAlignedProxy = !placementTransform.identity();
        if (worldAlignedProxy) ++worldProxyPlacements;

        std::vector<int> instanceIdByProperty(propertyMeshCount, -1);
        int addedInstanceCount = 0;
        for (const size_t meshIndex : activeMeshIndices) {
            Instance instance{};
            instance.meshId = worldAlignedProxy
                ? -1 : meshIdByProperty[meshIndex];
            instance.object2worldMatrix = objectTransform;
            instance.world2objectMatrix =
                glm::inverse(objectTransform);
            instanceIdByProperty[meshIndex] = instanceCount + addedInstanceCount;
            // world2objectMatrix stores the true inverse of objectTransform;
            // shaders transform normals with transpose(mat3(world2objectMatrix)).
            instanceio->instances.emplace_back(instance);

            InstanceLink instanceLink{};
            instanceLink.meshId = static_cast<uint32_t>(meshIdByProperty[meshIndex]);
            instanceio->instanceLinks.emplace_back(instanceLink);
            ++addedInstanceCount;
        }

        // 4a：统计量——新写入格数、与已有格重叠数、被场景边界裁掉的格数。
        size_t insertedForPlacement = 0;
        size_t overlappedForPlacement = 0;
        size_t clippedForPlacement = 0;
        size_t roofOverWall = 0;
        // A rim cell can store only the roof state. Keep its wall strip for the
        // contiguous wall immediately below, independent of mesh insertion order.
        struct RimStrip { glm::ivec3 cell; int instance; glm::vec3 normal; float area; };
        std::vector<RimStrip> rimStrips;
        constexpr float roofThreshold = 0.7071f;
        const size_t voxelMeshCount = legacyBuildingFaces ? 1U : propertyMeshCount;
        for (size_t meshIndex = 0; meshIndex < voxelMeshCount; ++meshIndex) {
            if (meshIdByProperty[meshIndex] < 0
                || instanceIdByProperty[meshIndex] < 0) continue;
            const std::vector<float>& leafDensities = propertyLeafDensities[meshIndex];
            const auto& lookup = localVoxelLookup[meshIndex];
            if (lookup.empty()) continue;
            const ReprojectedMesh* reprojection = nullptr;
            if (mixAccumulator && placementTransform.needsReprojection()) {
                try {
                    reprojection = &projectMesh(meshIndex, placementTransform);
                } catch (const std::exception& error) {
                    static thread_local std::string lastWarnedObj;
                    if (lastWarnedObj != entity.objFile) {
                        lastWarnedObj = entity.objFile;
                        std::cerr << "stream-engine: warning: heterogeneous voxel reprojection failed for "
                                  << entity.objFile << " (" << error.what()
                                  << "); falling back to homogeneous inverse-mapped voxels\n";
                    }
                    reprojection = nullptr;
                }
            }
            std::vector<std::pair<glm::ivec3, size_t>> picks;
            if (reprojection) {
                picks.reserve(reprojection->cells.size());
                for (size_t index = 0; index < reprojection->cells.size(); ++index)
                    picks.emplace_back(reprojection->cells[index], index);
            } else {
            // 4b：逆映射。把局部包围盒的 8 个角变换到世界格范围，再遍历范围内每个世界格，
            //     由格中心反变换回局部体元坐标，查表得到对应局部体元。
            const glm::mat4 localToGrid = rotation * scale;
            const glm::mat4 gridToLocal = glm::inverse(localToGrid);
            glm::vec3 gridLower(std::numeric_limits<float>::max());
            glm::vec3 gridUpper(std::numeric_limits<float>::lowest());
            for (int corner = 0; corner < 8; ++corner) {
                const glm::vec3 point(
                    corner & 1 ? localBounds[meshIndex].second.x : localBounds[meshIndex].first.x,
                    corner & 2 ? localBounds[meshIndex].second.y : localBounds[meshIndex].first.y,
                    corner & 4 ? localBounds[meshIndex].second.z : localBounds[meshIndex].first.z);
                const glm::vec3 mapped(localToGrid * glm::vec4(point, 1.0f));
                gridLower = glm::min(gridLower, mapped);
                gridUpper = glm::max(gridUpper, mapped);
            }
            const glm::ivec3 cellLower(glm::floor(gridLower));
            const glm::ivec3 cellUpper(glm::ceil(gridUpper));
            // DEFERRED[中] 物理: 植被（介质）逆映射只取世界格中心对应的单个局部体元；对非 90° 旋转或 scale<1 的实例，单体元厚的叶片层会因中心点落在相邻空格而出现漏格，scale<1 时多个局部体元合并为一格也只计其中一个的叶面积；建议：按叶面积守恒做多点超采样或正向光栅化三角形到世界网格。（不透明网格的对角缝已闭合，见下。）
            // 作用：把世界格内一点反变换到局部坐标，返回其所在局部体元（找不到则 end()）。
            auto findLocal = [&](const glm::vec3& gridPoint) {
                const glm::vec3 localPoint(gridToLocal * glm::vec4(gridPoint, 1.0f));
                return lookup.find(ObjVoxelCoord{
                    static_cast<int>(std::floor(localPoint.x)),
                    static_cast<int>(std::floor(localPoint.y)),
                    static_cast<int>(std::floor(localPoint.z))});
            };
            // Centre test: the world cell takes the local voxel its centre
            // maps into.
            // picks：被选中的（世界格, 局部体元下标）列表。
            // 2026-12-30：按高度层并行查表，再按层序拼接，picks 的顺序与串行遍历（Y、Z、X）相同。
            std::vector<std::vector<std::pair<glm::ivec3, size_t>>> layers(
                static_cast<size_t>(std::max(0, cellUpper.y - cellLower.y)));
            histream::cpu::parallelRanges(layers.size(), 1, sceneThreadCount(), [&](size_t begin, size_t end) {
                for (size_t layer = begin; layer < end; ++layer) {
                    const int cellY = cellLower.y + static_cast<int>(layer);
                    for (int cellZ = cellLower.z; cellZ < cellUpper.z; ++cellZ)
                    for (int cellX = cellLower.x; cellX < cellUpper.x; ++cellX) {
                        const glm::ivec3 cell(cellX, cellY, cellZ);
                        const auto found = findLocal(glm::vec3(cell) + glm::vec3(0.5f));
                        if (found != lookup.end()) layers[layer].emplace_back(cell, found->second);
                    }
                }
            });
            size_t pickCount = 0;
            for (const auto& layer : layers) pickCount += layer.size();
            picks.reserve(pickCount);
            for (const auto& layer : layers) picks.insert(picks.end(), layer.begin(), layer.end());
            // Opaque meshes (walls, roofs, wood, ground, water) of rotated or
            // scaled placements: the centre test turns a one-voxel shell into
            // a diagonal staircase whose cells touch only along an edge. A ray
            // that hits a face near such an edge probes the cell 0.05 cell
            // ahead (getVoxelIdSemi), finds the empty diagonal neighbour and
            // passes through. Close each step with one of the two face cells
            // between the pair (the one more of whose 2x2x2 sub-points lie in
            // the object), so the shell stays face-connected and opaque, as
            // the unrotated shell is. Unrotated, unscaled placements keep the
            // centre test.
            // 4c：不透明网格补缝（原因见上文）：对只沿棱相接的对角台阶格，在两个相邻面格中
            //     挑 2×2×2 子采样点落入物体更多的一个补上，使外壳保持面连通。
            if (worldAlignedProxy && propertyOpaque[meshIndex] && !picks.empty()) {
                std::unordered_map<ObjVoxelCoord, size_t, ObjVoxelCoordHash> picked;
                picked.reserve(picks.size() * 2);
                for (const auto& pick : picks)
                    picked.emplace(ObjVoxelCoord{pick.first.x, pick.first.y, pick.first.z},
                                   pick.second);
                auto isPicked = [&picked](const glm::ivec3& c) {
                    return picked.count(ObjVoxelCoord{c.x, c.y, c.z}) > 0;
                };
                auto subHits = [&](const glm::ivec3& c, size_t& localIndex) {
                    int hits = 0;
                    for (int sample = 0; sample < 8; ++sample) {
                        const auto found = findLocal(glm::vec3(c) + glm::vec3(
                            sample & 1 ? 0.75f : 0.25f,
                            sample & 2 ? 0.75f : 0.25f,
                            sample & 4 ? 0.75f : 0.25f));
                        if (found == lookup.end()) continue;
                        if (hits == 0) localIndex = found->second;
                        ++hits;
                    }
                    return hits;
                };
                const size_t centrePicks = picks.size();
                for (size_t index = 0; index < centrePicks; ++index) {
                    const glm::ivec3 cell = picks[index].first;
                    for (int a = 0; a < 3; ++a)
                    for (int b = a + 1; b < 3; ++b)
                    for (int signs = 0; signs < 4; ++signs) {
                        glm::ivec3 stepA(0), stepB(0);
                        stepA[a] = signs & 1 ? -1 : 1;
                        stepB[b] = signs & 2 ? -1 : 1;
                        const glm::ivec3 first = cell + stepA;
                        const glm::ivec3 second = cell + stepB;
                        if (!isPicked(cell + stepA + stepB)
                            || isPicked(first) || isPicked(second)) continue;
                        size_t firstLocal = picks[index].second;
                        size_t secondLocal = picks[index].second;
                        const int firstHits = subHits(first, firstLocal);
                        const int secondHits = subHits(second, secondLocal);
                        const bool useSecond = secondHits > firstHits;
                        const glm::ivec3 add = useSecond ? second : first;
                        const size_t addLocal = useSecond ? secondLocal : firstLocal;
                        picked.emplace(ObjVoxelCoord{add.x, add.y, add.z}, addLocal);
                        picks.emplace_back(add, addLocal);
                    }
                }
            }
            }
            // 4d：把选中的世界格写入体元场景。越出场景范围的格计入 clipped 并跳过。
            //     leafDensity 随实例缩放 k 除以 k（面元面积 ×k²，分布到 k³ 个世界格）；
            //     格子尚无体元则新建 VoxelLink（法向仅不透明网格有，地面法向不允许朝下），
            //     重叠时累加叶面积密度，除同一放置点的普通建筑墙顶交界外保留首个归属。
            const bool building = buildingSurface[meshIndex];
            const auto& normals = propertyNormals[meshIndex];
            auto worldNormal = [&](size_t localIndex) {
                glm::vec3 normal(0.0f);
                if (reprojection) normal = reprojection->normals[localIndex];
                else if (localIndex < normals.size()) normal = glm::vec3(rotation * glm::vec4(normals[localIndex], 0.0f));
                // Ground cannot face downward; such cells come from flipped winding.
                return propertyGround[meshIndex] && normal.y < 0.0f ? -normal : normal;
            };
            // 记录最终归属表面的裁剪面积（以一个格面为单位），与植被密度开关无关。
            // 缩放实例沿用逆映射的面积密度近似；非建筑格留 0，不改变 GPU 布局。
            auto buildingArea = [&](size_t localIndex) {
                return localIndex < leafDensities.size()
                    ? leafDensities[localIndex] * modelio->stepsize_surface / std::max(scaleValue, 1.0e-6f)
                    : 0.0f;
            };
            auto& areas = voxelio->buildingFaceAreas;
            for (const auto& pick : picks) {
                const glm::ivec3 cell = pick.first;
                const size_t localIndex = pick.second;
                // Instance scale k: a local voxel's facet area grows by k^2 and
                // spreads over k^3 world cells.
                const float leafDensity = !entity.leafDensityFromGeometry ? 0.0f : reprojection
                    ? reprojection->surface[localIndex].hex.rho : localIndex < leafDensities.size()
                        ? leafDensities[localIndex] / std::max(scaleValue, 1.0e-6f) : 0.0f;
                const glm::ivec3 voxelId = gridShift + cell;

                if (voxelId.x < 0 || voxelId.z < 0 || voxelId.y < 0 ||
                    voxelId.x >= modelio->voxelSize_XZY.x ||
                    voxelId.y >= sceneVoxelHeight ||
                    voxelId.z >= modelio->voxelSize_XZY.z) {
                    ++clippedForPlacement;
                    continue;
                }

                if (worldAlignedProxy) {
                    const ObjVoxelCoord proxyCell{voxelId.x, voxelId.y, voxelId.z};
                    if (worldProxyCells[meshIndex].insert(proxyCell).second)
                        worldProxyOrder[meshIndex].push_back(voxelId);
                }

                const nanovdb::Coord coord(voxelId.x, voxelId.y, voxelId.z);
                const ObjVoxelCoord worldCoord{voxelId.x, voxelId.y, voxelId.z};
                RotatedHexContribution contribution;
                const bool hasContribution = reprojection || (mixAccumulator && heterogeneousContribution(meshIndex,
                    glm::ivec3(propertyMeshes[meshIndex].voxelIds[localIndex]), rotationValue, contribution));
                if (reprojection)
                    contribution = rotateHexContribution(reprojection->surface[localIndex], reprojection->sampleN, 0.0f);
                const int existingIndex = accessor.getValue(coord);
                std::vector<int> linkIndices;

                if (existingIndex < 0) {
                    const int firstLink = voxelCount;
                    accessor.setValue(coord, firstLink);
                    VoxelLink link{};
                    link.voxelId = voxelId;
                    link.instanceId = instanceIdByProperty[meshIndex];
                    link.aeroId = 0;
                    link.faceId = 0;
                    link.isValid = 1;
                    link.leafDensity = leafDensity;
                    link.hexId = -1;
                    if (propertyOpaque[meshIndex]) link.normal = worldNormal(localIndex);
                    voxelio->voxellinks.emplace_back(link);
                    if (building) {
                        if (areas.size() <= size_t(firstLink)) areas.resize(size_t(firstLink) + 1, 0.0f);
                        areas[firstLink] = buildingArea(localIndex);
                    }
                    linkIndices.push_back(voxelCount++);
                    ++insertedForPlacement;
                } else {
                    ++overlappedForPlacement;
                    // DEFERRED[低] 物理: 不同类型（如植被和建筑）重叠时仍由先写入者决定类型，
                    // 仅累加 leafDensity，不能表达两类表面；可另行告警或采用混合模型。
                    if (existingIndex < static_cast<int>(voxelio->voxellinks.size())) {
                        auto& existing = voxelio->voxellinks[existingIndex];
                        existing.leafDensity += leafDensity;
                        // 本放置点的实例按 activeMeshIndices 连续登记。明确的屋面优先于墙和未知法向。
                        const int localInstance = existing.instanceId - instanceCount;
                        if (building && localInstance >= 0 && localInstance < addedInstanceCount
                            && buildingSurface[activeMeshIndices[localInstance]] && size_t(existingIndex) < areas.size()) {
                            const glm::vec3 normal = worldNormal(localIndex);
                            const bool oldRoof = std::abs(existing.normal.y) >= roofThreshold;
                            const bool newRoof = std::abs(normal.y) >= roofThreshold;
                            if (!oldRoof && newRoof) {
                                if (glm::length(existing.normal) > 0.5f)
                                    rimStrips.push_back({voxelId, existing.instanceId, existing.normal, areas[existingIndex]});
                                existing.instanceId = instanceIdByProperty[meshIndex];
                                existing.normal = normal;
                                areas[existingIndex] = buildingArea(localIndex);
                                ++roofOverWall;
                            } else if (oldRoof && !newRoof && glm::length(normal) > 0.5f) {
                                rimStrips.push_back({voxelId, instanceIdByProperty[meshIndex], normal, buildingArea(localIndex)});
                            }
                        }
                    }
                    if (mixAccumulator) {
                        const auto found = mixAccumulator->cells.find(worldCoord);
                        if (found != mixAccumulator->cells.end()) {
                            linkIndices = found->second.linkIndices;
                        }
                    }
                }

                // 异质体元：把该实例的 HEX 贡献并入世界格累加器（稍后由 finalizeHexMixtures 汇总）。
                if (hasContribution && !linkIndices.empty()) {
                    addHexContribution(
                        *mixAccumulator, worldCoord, linkIndices, contribution,
                        meshio->meshLinks[meshIdByProperty[meshIndex]]);
                }
            }
        }

        size_t attached = 0;
        for (const auto& strip : rimStrips) {
            const auto& p = strip.cell;
            if (p.y <= 0) continue;
            const int below = accessor.getValue(nanovdb::Coord(p.x, p.y - 1, p.z));
            if (size_t(below) >= voxelio->buildingFaceAreas.size()) continue;
            const auto& wall = voxelio->voxellinks[below];
            if (wall.instanceId != strip.instance || std::abs(wall.normal.y) >= roofThreshold
                || glm::dot(wall.normal, strip.normal) < 0.95f) continue;
            voxelio->buildingFaceAreas[below] += strip.area;
            ++attached;
        }
        instanceCount += addedInstanceCount;
        std::cout << "OBJ placement " << placementIndex
                  << " terrain-height=" << terrainHeight * modelio->stepsize_surface
                  << "m inserted=" << insertedForPlacement
                  << " mesh-overlap=" << overlappedForPlacement
                  << " clipped=" << clippedForPlacement
                  << " roof-over-wall=" << roofOverWall
                  << " wall-rim-attached=" << attached << '/' << rimStrips.size() << std::endl;
    }

    // World-aligned proxies of the rotated/scaled placements (see above).
    // Vertices are world cell indices; the translation by -sceneHalf is the
    // one every unrotated instance applies, so the faces lie exactly on the
    // cell boundaries/mid planes used by getVoxelIdSemi and nanovdbGet.
    for (const size_t meshIndex : activeMeshIndices) {
        const auto& cells = worldProxyOrder[meshIndex];
        if (cells.empty()) continue;
        // 步骤 5：为每个属性网格由实际填充的世界格重建一个平移变换的代理网格，
        //     并合并共享顶点（角点坐标 ×2 取整作为键）；对应的实例只含这一个网格。
        PrimMesh proxy = designer.createTriVoxels(cells, propertyOpaque[meshIndex]);
        if (proxy.indices.empty()) continue;
        {
            // createTriVoxels writes three vertices per triangle; corners
            // (integer or half-integer cell coordinates, exact in float) are
            // shared here, keeping the triangle list and positions unchanged.
            std::unordered_map<ObjVoxelCoord, uint32_t, ObjVoxelCoordHash> corner;
            corner.reserve(proxy.vertices.size() / 3);
            std::vector<VertexAttribute> shared;
            shared.reserve(proxy.vertices.size() / 3);
            for (uint32_t& index : proxy.indices) {
                const glm::vec3 p = proxy.vertices[index].pos * 2.0f;
                const ObjVoxelCoord key{static_cast<int>(std::lround(p.x)),
                                        static_cast<int>(std::lround(p.y)),
                                        static_cast<int>(std::lround(p.z))};
                const auto inserted = corner.emplace(
                    key, static_cast<uint32_t>(shared.size()));
                if (inserted.second) shared.push_back(proxy.vertices[index]);
                index = inserted.first->second;
            }
            proxy.vertices = std::move(shared);
            proxy.nVertices = static_cast<uint32_t>(proxy.vertices.size());
        }
        const int proxyMeshId = modelMeshCount + addedMeshCount;
        proxy.meshId = proxyMeshId;
        const size_t triangles = proxy.indices.size() / 3;
        const MeshLink proxyLink = meshio->meshLinks[meshIdByProperty[meshIndex]];
        meshio->primMeshes.emplace_back(std::move(proxy));
        meshio->meshLinks.emplace_back(proxyLink);
        ++addedMeshCount;

        const glm::mat4 proxyTransform = glm::translate(
            glm::mat4(1.0f), -glm::vec3(sceneHalf));
        Instance instance{};
        instance.meshId = proxyMeshId;
        instance.object2worldMatrix = proxyTransform;
        instance.world2objectMatrix = glm::inverse(proxyTransform);
        instanceio->instances.emplace_back(instance);
        InstanceLink instanceLink{};
        instanceLink.meshId = static_cast<uint32_t>(proxyMeshId);
        instanceio->instanceLinks.emplace_back(instanceLink);
        ++instanceCount;
        std::cout << "OBJ world-aligned proxy: mesh="
                  << (separateMeshes ? entity.meshNames[meshIndex] : "all")
                  << " placements=" << worldProxyPlacements
                  << " cells=" << cells.size()
                  << " triangles=" << triangles
                  << " vertices=" << meshio->primMeshes.back().nVertices << std::endl;
    }

    modelMeshCount += addedMeshCount;
    return true;
}

} // namespace

// 模块：RayTracing 模式的 OBJ 场景构建。
// 作用：生成背景网格（平地、网格化平地或 DEM 地形）与各 OBJ 对象的网格、实例，
//       写入 raytracingio 的 meshio（objMeshes/meshLinks）与 instanceio（instances/instanceLinks）。
// 输入：fileio 中的 RaytracingXml 场景配置（背景、objEntities 及其放置点/缩放/旋转）。
// 坐标：配置里场景尺寸 (x,y,z) = (长, 宽, 高)；实例世界坐标取 (x-X/2, 高度, y-Y/2)，
//       即水平居中、y 向上；旋转为绕 y 轴 -angle 度。
// 步骤：1 记录场景尺寸；2 建背景网格/链接/实例；3 逐 OBJ 实体读放置点；
//       4 逐网格建 MeshLink，逐放置点建实例与实例链接。
bool Scene::createObjScene(std::shared_ptr<FileIO> &fileio, std::shared_ptr<RaytracingIO> &raytracingio) {


    float x = fileio->m_pRaytracingXml->scenexml.background.sceneSize.x; // lenght
    float y = fileio->m_pRaytracingXml->scenexml.background.sceneSize.y; // width
    float z = fileio->m_pRaytracingXml->scenexml.background.sceneSize.z; // height
/*    raytracingio->sMin = glm::vec3(-x / 2.0, 0, -y / 2.0);
    raytracingio->sMax = glm::vec3(x / 2.0, z, y / 2.0);*/
    // 步骤 1：sceneSize 为 (长, 宽, 高)；voxelSize 此处借用为 (x, 高, y) 的顺序（XZY）。
    raytracingio->sceneSize = glm::vec3(x,y,z);
    raytracingio->sceneOrigin = fileio->m_pRaytracingXml->scenexml.background.sceneOrigin;

    raytracingio->voxelSize = glm::vec3(x,z,y);
    raytracingio->voxelOrigin =  glm::vec3(0,0,0);


    bool isInterp = false;
    auto & meshio = raytracingio->m_meshio;
    auto & instanceio = raytracingio->m_instanceio;
    auto & scenexml = fileio->m_pRaytracingXml->scenexml;

    //auto & sceneio = raytracingio->m_sceneio;

    ObjLoader loader;

    //-------------------------
    //-- Background Mesh
    //-------------------------
    // 步骤 2：背景网格。有 DEM 时由 DEM 生成地形网格并导出 dem.obj 到工程目录，
    // 后续放置点的高度将插值到该地形（isInterp）；否则按背景光谱是否启用物理纹理，
    // 选择细分网格背景（纹理需要）或单个平面。
    if(scenexml.background.isDEM) {
        loader.creatBackgroundFromDEM(
            scenexml.background.DEMFile,
            scenexml.background.sceneSize,
            scenexml.background.stepsize_surface);
        std::string objDir = fileio->m_pRaytracingXml->projectDir + "/dem.obj";
        outputObjMesh(loader.m_objmesh, objDir);
        isInterp = true;
//        return false;
    }else{
        const auto& spectra = fileio->m_pRaytracingXml->spectralxmls;
        const auto background = std::find_if(spectra.begin(), spectra.end(), [&](const SpectralXml& item) {
            return item.spectralName == scenexml.background.bgSpectralName;
        });
        if (background != spectra.end() && background->physicalTextureEnabled)
            loader.createGridBackground(scenexml.background.sceneSize, scenexml.background.stepsize_surface);
        else
            loader.createBackground(scenexml.background.sceneSize);
    }
    //n_modelmesh = 0;
    // n_modelmesh：已登记的网格计数，同时是下一个网格的 meshId（背景为 0）。
    int & n_modelmesh = raytracingio->n_modelmesh;
    loader.m_objmesh.meshId = n_modelmesh;
    meshio->objMeshes.emplace_back(loader.m_objmesh);

//    std::string outpath = "D:/data/sim_albedo/demTest.obj";
//    outputObjMesh(loader.m_objmesh, outpath);
    //-------------------------
    //-- Background MeshLink
    //-------------------------
    MeshLink bgMeshLink{};
    bgMeshLink.type = int(Type::SOIL);
    std::string bgSpectralName = fileio->m_pRaytracingXml->scenexml.background.bgSpectralName;
    bgMeshLink.spectralId =  requiredId(meshio->spectralNames, bgSpectralName, "spectral");
    std::string bgThermalName =
        fileio->m_pRaytracingXml->scenexml.background.bgThermalName;
    int bgThermalIndex = 0;
    // DEFERRED[低] 错误处理: 背景热属性名未找到时静默使用 0 号条目，而网格/体元路径的 mappedId 至少会告警；拼写错误会让背景使用错误温度；建议：改用 mappedId 或 requiredId 统一处理。
    const auto bgThermalIt = meshio->thermalNames.find(bgThermalName);
    if (bgThermalIt != meshio->thermalNames.end())
        bgThermalIndex = bgThermalIt->second;
    bgMeshLink.thermalId = bgThermalIndex;
    bgMeshLink.angularEffectStrength =
        fileio->m_pRaytracingXml->scenexml.background.angularEffectStrength;
    meshio->meshLinks.emplace_back(bgMeshLink);
    // 2026-12-15 配置级三维微波：按 meshId 记录微波表面类别与土壤含水量（仅供 CPU 微波渲染，不进 GPU 缓冲）。
    // 背景的 MeshLink.type 固定为 SOIL（光学着色器约定不变），微波类别按背景 materialType 取（Water → 水面）。
    const auto bsmMoisture = [&](const std::string& spectralName) -> float {
        for (const auto& spectrum : fileio->m_pRaytracingXml->spectralxmls)
            if (spectrum.spectralName == spectralName)
                return spectrum.type == spectralType::BSM ? spectrum.bsm.SMC : -1.0f;
        return -1.0f;
    };
    const auto kindForType = [](int type) -> int {
        switch (static_cast<Type>(type)) {
        case Type::SOIL: return static_cast<int>(histream::mw3d::SurfaceKind::Soil);
        case Type::VEGETATION: return static_cast<int>(histream::mw3d::SurfaceKind::Vegetation);
        case Type::WATER: return static_cast<int>(histream::mw3d::SurfaceKind::Water);
        case Type::BUILDING: return static_cast<int>(histream::mw3d::SurfaceKind::Building);
        default: return static_cast<int>(histream::mw3d::SurfaceKind::Other);
        }
    };
    raytracingio->microwaveKindByMesh.clear();
    raytracingio->microwaveSoilMoistureByMesh.clear();
    raytracingio->microwaveKindByMesh.push_back(scenexml.background.type == Type::WATER
        ? static_cast<int>(histream::mw3d::SurfaceKind::Water) : static_cast<int>(histream::mw3d::SurfaceKind::Soil));
    raytracingio->microwaveSoilMoistureByMesh.push_back(bsmMoisture(bgSpectralName));
    //-------------------------
    //-- Background Instance
    //-------------------------
    Instance bgInstance{};
    bgInstance.meshId = static_cast<uint32_t>(n_modelmesh);
    n_modelmesh++;
    glm::mat4 bgunit = glm::mat4(1.0f);
    glm::vec3 bgShift = glm::vec3{0, 0, 0};
    glm::vec3 bgScale = glm::vec3{1.0, 1.0, 1.0};
    glm::mat4 bgMat = glm::scale(bgunit, bgScale) * glm::translate(bgunit,bgShift);
    bgInstance.object2worldMatrix = bgMat;
    bgInstance.world2objectMatrix = glm::inverse(bgMat);
    instanceio->instances.emplace_back(bgInstance);


    //-------------------------
    //-- Background InstanceLink
    //-------------------------
    InstanceLink bgInstanceLink{};
    bgInstanceLink.meshId = bgInstance.meshId;
    instanceio->instanceLinks.emplace_back(bgInstanceLink);

    /// ------------------------------------
    /// Scene
    ///-------------------------------------



   // outputModel(loader.m_objmesh, m_pRaytracingXml->setting.outDir + "/background.obj");
   // std::cout << "Export background.obj" << std::endl;



    //-------------------------
    //-- Obj Models
    //-------------------------
    // 步骤 3：逐 OBJ 实体处理放置点——来自文件、或缺省的场景中心单个实例；
    // 有 DEM 时把放置点高度（z）插值到地形上。位置约定：x=北、y=东、z=高。
    int n_obj = fileio->m_pRaytracingXml->scenexml.objEntities.size();
    for (int kobj = 0; kobj < n_obj; kobj++)
    {
        auto &objEntity = fileio->m_pRaytracingXml->scenexml.objEntities[kobj];



        std::vector<Utils::PositionRecord> placements;
        if (objEntity.isFromFile) {
            placements = Utils::readPositionFile(objEntity.file);
        } else if (objEntity.objDistributions.empty()) {
            // Same default as FacetRT: one unscaled instance at the scene centre.
            Utils::PositionRecord centre;
            centre.x = x * 0.5f;
            centre.y = y * 0.5f;
            placements.push_back(centre);
        }
        if (!placements.empty()) {
            if (isInterp)
            {
                std::vector<float> north(placements.size()), east(placements.size()), height(placements.size());
                for (size_t kin = 0; kin < placements.size(); ++kin) {
                    north[kin] = placements[kin].x;
                    east[kin] = placements[kin].y;
                    height[kin] = placements[kin].z;
                }
                loader.interpolateZValues(scenexml.background.sceneSize,
                    north.data(), east.data(), height.data(), static_cast<int>(placements.size()));
                for (size_t kin = 0; kin < placements.size(); ++kin) placements[kin].z = height[kin];
            }

            objEntity.objDistributions.resize(placements.size());
            objEntity.scales.resize(placements.size());
            objEntity.rotations.resize(placements.size());
            for (size_t kin = 0; kin < placements.size(); ++kin)
            {
                objEntity.objDistributions[kin] = glm::vec3(placements[kin].x, placements[kin].y, placements[kin].z);
                objEntity.scales[kin] = placements[kin].scale;
                objEntity.rotations[kin] = placements[kin].rotation;
            }
        }

        // 步骤 4：逐网格名加载网格（空网格跳过）、建 MeshLink（光谱必填；热属性名找不到则取 0），
        // 再为每个放置点生成实例：变换 = 平移 × 绕 y 轴旋转 × 缩放，实例链接指向同一网格。
        std::string fileName = objEntity.filePath;
        std::string objName = objEntity.objName;
        int n_mesh = objEntity.meshNames.size();
        for (int kmesh = 0; kmesh < n_mesh; kmesh++)
        {
            /// ------------------------------------
            /// model/mesh
            ///-------------------------------------
            std::string meshName = objEntity.meshNames[kmesh];
            if (objEntity.spectralNames.empty())
                throw std::runtime_error("Missing spectral binding for OBJ mesh: " + meshName);
            const size_t meshBinding =
                std::min(static_cast<size_t>(kmesh), objEntity.spectralNames.size() - 1);
            std::string spectralName = objEntity.spectralNames[meshBinding];
            std::string thermalName;

            ObjLoader loader1;
            // A single binding may be the object-name fallback: an unmatched
            // name then loads the whole OBJ, as the voxel modes do.
            loader1.loadMesh(fileName, meshName, n_mesh > 1);
            if (loader1.m_objmesh.indices.empty()) {
                std::cerr << "OBJ mesh skipped (no triangles): " << meshName
                          << " in " << fileName << std::endl;
                continue;
            }
            loader1.m_objmesh.meshId = n_modelmesh;
            meshio->objMeshes.emplace_back(loader1.m_objmesh);

            /// ------------------------------------
            /// Mesh Link
            ///-------------------------------------

            int spectralIndex = requiredId(meshio->spectralNames, spectralName, "spectral");
            // A5-5：热属性与类型绑定与光谱和体元路径（mappedId）统一：列表短于网格数时沿用最后一项，未知热属性名告警并回退 0。
            int thermalIndex = mappedId(meshio->thermalNames, objEntity.thermalNames,
                                        static_cast<size_t>(kmesh), "thermal");
            MeshLink meshLink{};
            meshLink.type = int(objEntity.types.empty()
                ? Type{}
                : objEntity.types[std::min(static_cast<size_t>(kmesh), objEntity.types.size() - 1)]);
            meshLink.spectralId = spectralIndex;
            meshLink.thermalId = thermalIndex;
            meshio->meshLinks.emplace_back(meshLink);
            raytracingio->microwaveKindByMesh.push_back(objEntity.microwaveKinds.empty()
                ? kindForType(meshLink.type)
                : objEntity.microwaveKinds[std::min(static_cast<size_t>(kmesh), objEntity.microwaveKinds.size() - 1)]);
            raytracingio->microwaveSoilMoistureByMesh.push_back(bsmMoisture(spectralName));

            int n_instancet = objEntity.objDistributions.size();
            objEntity.scales.resize(objEntity.objDistributions.size(), 1.0f);
            objEntity.rotations.resize(objEntity.objDistributions.size(), 0.0f);
/*            if(n_instancet > 100){
                n_instancet = 100;
            }*/

            for (int kinstance = 0; kinstance < n_instancet; kinstance++)
            {
                /// ------------------------------------
                /// Instance
                ///-------------------------------------
                Instance instance{};
                instance.meshId = static_cast<uint32_t>(n_modelmesh);
                glm::vec3 shift0 = objEntity.objDistributions[kinstance];
                float scale0 = objEntity.scales[kinstance];
                float angle0 = objEntity.rotations[kinstance];

                //nvmath::vec3f shift = nvmath::vec3f{ shift0.x - x/2.0,shift0.z,shift0.y - z/2.0 };
                glm::vec3 shift;
                shift = glm::vec3{shift0.x - x / 2.0, shift0.z, shift0.y - y / 2.0};


                glm::mat4 unit = glm::mat4(1.0f);
                glm::vec3 scale = glm::vec3(scale0);
                glm::mat4 rotation = glm::rotate(unit, glm::radians(-angle0), glm::vec3(0.0, 1.0, 0.0));
                glm::mat4 mat = glm::translate(unit, shift) * rotation * glm::scale(unit, scale);
                instance.object2worldMatrix = mat;
                instance.world2objectMatrix = glm::inverse(mat);
                instanceio->instances.emplace_back(instance);

                /// ------------------------------------
                /// InstanceLink
                ///-------------------------------------
                InstanceLink instanceLink{};
                instanceLink.meshId = instance.meshId;
                instanceio->instanceLinks.emplace_back(instanceLink);
            }
            n_modelmesh++;
        }
    }



    return true;
}



//-----------------------------------------------------------
//--- n_moxelmesh,n_instance,n_voxel
//--- primMeshes, meshlink, instance, instanceLink, nanovdb, voxellink
//------------------------------------------------------------

// 模块：VoxelEB（体元能量平衡）场景构建入口。
// 输入：fileio->m_pVoxelebXml 中的背景（Background）与基元实体列表（primEntities）；
// 输出：voxellstio 中的 primMeshes / meshLinks / instances / instanceLinks / voxellinks，
//       以及把体元编号写入的 NanoVDB 稀疏网格（nanoHandle，空体元值 -1，其余为 voxel 序号）。
// 步骤：1) 建背景（地面/DEM）体元；2) 逐实体按类型分派：OBJ 体素化、树冠（单个形状或文件
//       形状）、建筑、水体；3) 异质体元模式下合并同一网格的多类别混合（HexMix）；4) 导出网格句柄。
// 说明：VoxelRT 版本（下文同名重载）流程相同，只是 IO 类型不同。
bool Scene::createPrimObjScene(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &voxellstio) {


    auto &scenexml = fileio->m_pVoxelebXml->scenexml;
    auto &voxellstxml = fileio->m_pVoxelebXml;
    auto &meshio = voxellstio->m_meshio;
    auto &instanceio = voxellstio->m_instanceio;
    auto &voxelio = voxellstio->m_voxelio;
    auto &background = fileio->m_pVoxelebXml->scenexml.background;
    nanovdb::GridBuilder<int32_t> nanoBuilder(-1);
    HexMixAccumulator hexMixtures;


    /// ------------------------------------
    /// Background
    ///-------------------------------------
    // 步骤 1：先建背景体元，使后续实体可用 NanoVDB 网格判断占用并叠加在地面之上。
    createPrimObj_Background(background, nanoBuilder, voxellstio);

    /// ------------------------------------
    /// voxel Components
    ///-------------------------------------
    for (int kVoxelModel = 0; kVoxelModel < scenexml.primEntities.size(); kVoxelModel++)
    {
        // 步骤 2：逐基元实体建体元；voxelizeFromObj 的实体走 OBJ 三角网体素化路径，其余按类型处理。
        auto &voxelEntity = scenexml.primEntities[kVoxelModel];
        // 本实体新增网格的微波/主动传感器表面类别（按网格顺序；多出的网格取最后一个）。
        const std::size_t firstMeshLink = voxellstio->m_meshio->meshLinks.size();
        struct KindRecorder {
            const PrimEntity& entity; MeshIO& meshio; std::size_t first;
            ~KindRecorder() {
                meshio.microwaveKinds.resize(first, -2);
                for (std::size_t m = first; m < meshio.meshLinks.size(); ++m)
                    meshio.microwaveKinds.push_back(entity.microwaveKinds.empty() ? -2
                        : entity.microwaveKinds[std::min(m - first, entity.microwaveKinds.size() - 1)]);
            }
        } recordKinds{voxelEntity, *voxellstio->m_meshio, firstMeshLink};

        if (voxelEntity.voxelizeFromObj) {
            createObjFilledVoxels(this, voxelEntity, nanoBuilder, voxellstio,
                                  background,
                                  voxellstio->heterogeneousVoxel
                                      ? &hexMixtures : nullptr);
            continue;
        }

        if (voxelEntity.type == Type::VEGETATION)
        {
            if(voxelEntity.isshapeFromFile == true)
            {
                createPrimObj_Crowns(voxelEntity, nanoBuilder, voxellstio, background);
            }else {
                createPrimObj_Crown(voxelEntity, nanoBuilder, voxellstio, background);
            }
        }else if(voxelEntity.type == Type::BUILDING)
        {
            createPrimObj_Building(voxelEntity, nanoBuilder, voxellstio, background);
        }else if(voxelEntity.type == Type::WATER)
        {
            createPrimObj_Crown(voxelEntity, nanoBuilder, voxellstio, background);
        }

    }
    // 步骤 3：异质体元模式下，把各实体累积的体元内多类别混合信息写入 meshLink / 体元数据。
    if (voxellstio->heterogeneousVoxel) {
        finalizeHexMixtures(hexMixtures, voxellstio);
    }
    voxellstio->m_voxelio->nanoHandle = nanoBuilder.getHandle<>();


    return true;
}

// 模块：VoxelEB 基元“单一形状”实体（树冠/水体/火雾等）的体元化。
// 作用：由 voxelEntity.shape 生成基元网格（VoxelDesigner::createTriEntity），登记网格与材质绑定，
//       再对每个放置点生成实例，把形状内的体元写入 NanoVDB 网格（值 = 体元序号，-1 表示空）。
// 输入：基元实体（形状、放置位置/文件、缩放、旋转、各类绑定名）、背景（DEM 取地面高度）；
// 输出：modelio 的 primMeshes/meshLinks/instances/instanceLinks/voxellinks 与计数器
//       n_modelmesh / n_instance / n_voxel；返回 true。
// 坐标：形状先由 XYZ 转为 XZY（第二轴为高度，见 XYZ2XZY）；体元索引为整数格点，
//       放置点以场景米计，按 stepsize_surface 换算格点；DEM 采样按 sceneSize 映射到整图，不按地理坐标配准。
bool Scene::createPrimObj_Crown(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder,std::shared_ptr<VoxelebIO> &modelio, const Background& background){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;
    Shape shape = voxelEntity.shape;
    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    // 步骤 1：生成形状网格并转为 XZY 轴序，登记为新的 primMesh（meshId = 当前 n_modelmesh）。
    // A5-6：不支持的形状类型或零尺寸生成的空网格不注册进 primMeshes（避免空 BLAS 崩溃），告警后跳过该实体。
    if (shape.shapetype != ShapeType::CUBE && shape.shapetype != ShapeType::ELLIPSOID) {
        std::cerr << "stream-engine: warning: primitive crown \"" << modelName
                  << "\" uses unsupported shape type " << static_cast<int>(shape.shapetype)
                  << " (only 0=CUBE, 1=ELLIPSOID supported); skipped\n";
        return true;
    }
    PrimMesh currentVoxelModelXYZ1;
    currentVoxelModelXYZ1 = loader.createTriEntity(shape, modelio->stepsize_surface);
    if (currentVoxelModelXYZ1.vertices.empty() || currentVoxelModelXYZ1.indices.empty()) {
        std::cerr << "stream-engine: warning: primitive crown \"" << modelName
                  << "\" produced an empty mesh (check non-positive dimensions); skipped\n";
        return true;
    }
    PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 0); // (1,1,0) => (1,0,1) with  height = 0

    // bool a = loader.outputPrimMesh("D:/data/field_data/Sim_homo_LAI_0.0_timeSeries/crown.obj", currentVoxelModel1);

    currentVoxelModel1.meshId = n_modelmesh;
    meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
    // 步骤 2：建立 MeshLink：光谱绑定必须存在（缺失抛异常），热/冠层/生化绑定缺失时回退到 0 号条目；
    //       水体不使用冠层；bioId 按类型分别指向叶生化、土壤或水体参数集。
    MeshLink meshlink1{};
    meshlink1.spectralId = requiredMappedId(meshio->spectralNames,
                                    voxelEntity.spectralNames, 0, "spectral");
    meshlink1.thermalId = mappedId(meshio->thermalNames,
                                   voxelEntity.thermalNames, 0, "thermal");
    meshlink1.canopyId = type == Type::WATER ? 0 :
        mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
    if (type == Type::VEGETATION) {
        meshlink1.bioId = mappedId(meshio->leafbioNames,
                                   voxelEntity.propNames, 0, "leaf biochemistry");
    } else if (type == Type::SOIL || type == Type::BUILDING) {
        meshlink1.bioId = mappedId(meshio->soilsetNames,
                                   voxelEntity.propNames, 0, "soil property");
    } else if (type == Type::WATER) {
        meshlink1.bioId = mappedId(meshio->watersetNames,
                                   voxelEntity.propNames, 0, "water property");
    }
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink1.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink1);

    // 参与介质的 structureType 编码与 fileio.cpp 一致：2 为火焰/烟，3 为雾。
    const Canopy* mediumCanopy = meshlink1.canopyId >= 0 &&
        static_cast<size_t>(meshlink1.canopyId) < meshio->canopies.size()
        ? &meshio->canopies[meshlink1.canopyId] : nullptr;
    const bool isParticipatingMedium = mediumCanopy != nullptr &&
        (mediumCanopy->structureType == 2 || mediumCanopy->structureType == 3);



    preparePrimitiveCrown(voxelEntity);
    removeUnusedPrimitiveMeshes(voxelEntity, modelio);
    // 步骤 4：逐放置点建实例并插入体元；没有新增任何体元的实例会在循环内被撤销。
    for (int kinstance = 0; kinstance < voxelEntity.primDistributions.size(); kinstance++) {
        // voxel instance1��change postion,

        const glm::vec3 placement = voxelEntity.primDistributions[kinstance];
        // Fire and fog positions are specified by horizontal centre and bottom
        // height. Primitive voxel geometry starts at its minimum corner.
        const float originX = placement.x -
            (isParticipatingMedium ? shape.length * 0.5f : 0.0f);
        const float originGroundY = placement.y -
            (isParticipatingMedium ? shape.width * 0.5f : 0.0f);
        // 火/雾等参与介质的放置点是水平中心，需减去半个形状尺寸得到最小角点；
        // 其他基元的放置点本身即最小角点。shift0 为 XZY 轴序的整数格点位移（水平、高度、水平）。
        glm::ivec3 shift0;
        // DEFERRED[中] 数值: float→int 隐式截断是向零取整，负坐标（如火/雾中心减半宽后 originX<0）会偏移一格，与 OBJ 路径使用的 std::floor 不一致；且 placement.z 与 DEM 高度相加后按 stepsize_surface 而非 stepsize_height 换算；建议：显式 std::floor，高度轴使用 stepsize_height。
        shift0 = {originX / modelio->stepsize_surface,
                  (placement.z + demHeightAboveMinimum(
                      background, placement.x, placement.y)) / modelio->stepsize_surface,
                  originGroundY / modelio->stepsize_surface};

        ///-----------------------------------------------------------------------------
        ///
        ///------------------------------------------------------------------------------
        // semiRange 为四舍五入的场景水平半宽（格数）。无旋转缩放时，实例平移用 shift0 − semiRange 居中；
        // NanoVDB 仍以场景边界为水平起点，格键为 shift0 + localVoxel，不减半宽。
        glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                         floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

        const voxel_placement::Transform transform(voxelEntity.scales[kinstance], voxelEntity.rotations[kinstance]);
        if (!transform.identity()) {
            if (isParticipatingMedium)
                throw std::runtime_error("A fire/fog primitive cannot be rotated or scaled: " + voxelEntity.primitiveName);
            addTransformedCrown(*modelio, acc, currentVoxelModel1, meshlink1, transform, shift0);
            continue;
        }
        const glm::mat4 mat = glm::translate(glm::mat4(1), glm::vec3(shift0 - semiRange));

        Instance instance1{};
        instance1.meshId = static_cast<uint32_t>(n_modelmesh);
        instance1.object2worldMatrix = mat;
        instance1.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance1);
        // voxel Instance Link
        InstanceLink instancelink1{};
        instancelink1.meshId = instance1.meshId;
        instanceio->instanceLinks.emplace_back(instancelink1);


        int isValid = 0;
        int insertedVoxelCount = 0;
        int occupiedVoxelCount = 0;
        int mediumVoxelCount = 0;

        // 逐体元写入 NanoVDB：网格值 < 0 表示该格尚未被占用，写入新体元序号 n_voxel 并登记 VoxelLink；
        // 已被占用的格保持原值（先到先得，不覆盖）。参与介质只保留落在介质形状内的体元。
        for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
            // this is what we did in the shader;
            // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
            const glm::ivec3 localVoxel = glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            if (isParticipatingMedium &&
                !keepParticipatingMediumVoxel(*mediumCanopy, localVoxel, shape,
                                              modelio->stepsize_surface)) continue;
            if (isParticipatingMedium) mediumVoxelCount++;
            glm::ivec3 Id = shift0 + localVoxel;
            // Primitive/base entities must be clipped to [0,N) exactly like
            // the OBJ path; otherwise out-of-domain cells enter NanoVDB and
            // periodic wrap maps them onto unrelated cells.
            if (!insideVoxelDomain(*modelio, Id)) continue;
            int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

            // the first bufferid;

            if (test < 0) {

                acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0

                VoxelLink voxelLink{};
                voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                voxelLink.instanceId = n_instance;
                voxelLink.aeroId = 0;
                voxelLink.faceId = 0; // center
                voxelLink.isValid = 1; // center
                modelio->m_voxelio->voxellinks.emplace_back(voxelLink);
                n_voxel++;
                isValid = 1;
                insertedVoxelCount++;

            } else if (isParticipatingMedium) {
                occupiedVoxelCount++;
            }
        }
        if (isParticipatingMedium) {
            std::cout << "Participating medium voxelization: "
                      << voxelEntity.primitiveName
                      << " placement=" << kinstance
                      << " candidates=" << currentVoxelModel1.voxelIds.size()
                      << " medium-shape=" << mediumVoxelCount
                      << " inserted=" << insertedVoxelCount
                      << " occupied=" << occupiedVoxelCount << '\n';
        }
        // 该放置点没有写入任何新体元（全部被占用或被裁掉）：撤销刚创建的实例，不计入 n_instance。
        if (isValid == 0) {
            instanceio->instances.pop_back();
            instanceio->instanceLinks.pop_back();
            continue;
        }

        n_instance++;

        //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
        //LOGI(info.c_str());
        // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
    }
    n_modelmesh = static_cast<int>(meshio->primMeshes.size());
    return true;
}

// 模块：VoxelEB 基元“形状文件”实体（逐行一棵树冠/一个形状）的体元化。
// 作用：读 voxelEntity.shapefile，每行定义一个形状，各自生成基元网格、MeshLink 和一个实例，
//       并把形状内体元写入 NanoVDB 网格（值 = 体元序号，-1 表示空；先到先得，不覆盖）。
// 输入：形状文件行 = 形状类型 高 宽 长 x y z（至少 7 列，多余列忽略），位置单位为米；
//       背景（用于叠加 DEM 地面高度）；输出：modelio 的 primMeshes/meshLinks/instances/
//       instanceLinks/voxellinks 与计数器 n_modelmesh/n_instance/n_voxel；返回 true。
// 约定：形状类型只允许 0、1、2（ShapeType 编号）；非数值行、列数不足、类型越界或
//       高/宽/长为负/非有限值都抛 runtime_error，不静默跳过。与单形状版本（Crown）相比：
//       不缩放不旋转，热属性固定用 0 号条目，不区分水体。
bool Scene::createPrimObj_Crowns(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder,std::shared_ptr<VoxelebIO> &modelio, const Background& background){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;

    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    // Rows: shapeType height width length x y z [scale rotation (unused)].
    size_t skippedShapeRows = 0;
    // 步骤 1：读入并校验形状文件；有非数值行或列数不足时立即报错。
    const auto shapeRows = Utils::readNumericRows(voxelEntity.shapefile, "crown shape file", skippedShapeRows);
    if (skippedShapeRows > 0)
        throw std::runtime_error("Crown shape file has non-numeric rows: " + voxelEntity.shapefile);
    for (const auto& row : shapeRows) {
        if (row.size() < 7)
            throw std::runtime_error("Crown shape rows need 7 columns (type height width length x y z): " + voxelEntity.shapefile);
    }

    // 步骤 2：逐行建形状：校验字段 → 生成网格 → 登记 MeshLink → 放置实例并写体元。
    // A5-6（健壮优先）：非法形状类型（仅 0/1 支持）或非正尺寸/空网格的行跳过并计数告警，不再整次中止或注册空 BLAS。
    size_t skippedInvalidShapes = 0;
    for (size_t k = 0; k < shapeRows.size(); k++) {
        const auto& row = shapeRows[k];

        const int shapeTypeInt = std::isfinite(row[0]) ? static_cast<int>(row[0]) : -1;
        if (!std::isfinite(row[0]) || (shapeTypeInt != 0 && shapeTypeInt != 1) ||
            !(row[1] > 0.0f) || !(row[2] > 0.0f) || !(row[3] > 0.0f) ||
            !std::isfinite(row[1]) || !std::isfinite(row[2]) || !std::isfinite(row[3])) {
            ++skippedInvalidShapes;
            continue;
        }
        Shape shape = Shape{ShapeType(shapeTypeInt), row[1], row[2], row[3], {row[4], row[5], row[6]}};


        PrimMesh currentVoxelModelXYZ1;
        currentVoxelModelXYZ1 = loader.createTriEntity(shape, modelio->stepsize_surface);
        if (currentVoxelModelXYZ1.vertices.empty() || currentVoxelModelXYZ1.indices.empty()) {
            ++skippedInvalidShapes;
            continue;
        }
        // mark = 1：轴序转换时同时保留逐体元的 isValids / faceIds（单形状版本用 mark = 0）。
        PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 1); // (1,1,0) => (1,0,1) with  height = 0
        currentVoxelModel1.meshId = n_modelmesh;
        meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
        std::string meshName1 = voxelEntity.meshNames.empty()
            ? voxelEntity.primitiveName : voxelEntity.meshNames.front();
        MeshLink meshlink1{};
        meshlink1.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 0, "spectral");
        // 形状文件路径不读取热属性绑定，固定使用 0 号热属性条目。
        meshlink1.thermalId = 0;
        meshlink1.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
        if (type == Type::VEGETATION) {
            // meshlink1.leafbioId = meshio->leafbioNames.find(propName)->second;
            meshlink1.bioId = requiredMappedId(meshio->leafbioNames, voxelEntity.propNames, 0, "leaf biochemistry");
        } else if (type == Type::SOIL || type == Type::BUILDING) {
            //  meshlink1.soilsetId = meshio->soilsetNames.find(propName)->second;
            meshlink1.bioId = requiredMappedId(meshio->soilsetNames, voxelEntity.propNames, 0, "soil property");
        }
        //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
        meshlink1.type = (int) type;
        meshio->meshLinks.emplace_back(meshlink1);

        // instance


        // 步骤 3：每个形状只有一个实例（位置取自形状行的 x y z，水平位置叠加 DEM 地面高度）。
        for (int kinstance = 0; kinstance < 1; kinstance++) {
            // voxel instance1��change postion,

            glm::ivec3 shift0;
            shift0 = {shape.pos.x / modelio->stepsize_surface,
                      (shape.pos.z + demHeightAboveMinimum(background, shape.pos.x, shape.pos.y)) / modelio->stepsize_surface,
                      shape.pos.y / modelio->stepsize_surface};

            ///-----------------------------------------------------------------------------
            /// Attention!!!!
            ///------------------------------------------------------------------------------
            glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                             floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

            // 形状文件不支持缩放/旋转（第 8、9 列即使存在也不使用）。
            float scale0 = 1;
            float angle0 = 0;
            glm::vec3 shift = glm::vec3(shift0) - glm::vec3(semiRange);  // (5,0,5)

            //
            glm::mat4 unit = glm::mat4(1.0f);
            glm::vec3 scale = glm::vec3(scale0);
            glm::mat4 angle = glm::rotate(unit, glm::radians(angle0), glm::vec3(0.0, 1.0, 0.0));
            glm::mat4 mat = glm::scale(unit, scale) * glm::translate(unit, shift);

            Instance instance1{};
            instance1.meshId = static_cast<uint32_t>(n_modelmesh);
            instance1.object2worldMatrix = mat;
            instance1.world2objectMatrix = glm::inverse(mat);
            instanceio->instances.emplace_back(instance1);
            // voxel Instance Link
            InstanceLink instancelink1{};
            instancelink1.meshId = instance1.meshId;
            instanceio->instanceLinks.emplace_back(instancelink1);


            int isValid = 0;

            for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
                // this is what we did in the shader;
                // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
                glm::ivec3 Id = shift0 + glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            // Keep primitive/base voxels inside the computational domain (see
            // the OBJ clipping path); out-of-range cells must not enter NanoVDB.
            if (!insideVoxelDomain(*modelio, Id)) continue;
                int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

                // the first bufferid;

                if (test < 0) {

                    acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                    glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0

                    VoxelLink voxelLink{};
                    voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                    voxelLink.instanceId = n_instance;
                    voxelLink.aeroId = 0;
                    voxelLink.faceId = 0; // center
                    voxelLink.isValid = 1; // center
                    modelio->m_voxelio->voxellinks.emplace_back(voxelLink);
                    n_voxel++;
                    isValid = 1;

                }
            }
            if (isValid == 0) {
                instanceio->instances.pop_back();
                instanceio->instanceLinks.pop_back();
                continue;
            }

            n_instance++;

            //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
            //LOGI(info.c_str());
            // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
        }
        n_modelmesh++;
    }
    if (skippedInvalidShapes > 0) {
        std::cerr << "stream-engine: warning: skipped " << skippedInvalidShapes
                  << " crown shape row(s) with unsupported type or non-positive/empty geometry in "
                  << voxelEntity.shapefile << '\n';
    }
    return true;
}

// 模块：VoxelEB 基元建筑的体元化（墙体 + 屋顶两套网格）。
// 作用：生成墙体网格与屋顶网格（形状来自 shape 或高度栅格 heightfile），登记为两个 MeshLink
//       （绑定序号 0 = 墙，1 = 屋顶），再对每个放置点创建墙/屋顶两个实例，并把建筑占据的体元
//       写入 NanoVDB 网格。
// 输入：基元建筑实体（shape 或 heightfile、放置点 primDistributions、缩放、旋转、绑定名）、背景；
// 输出：modelio 的 primMeshes/meshLinks/instances/instanceLinks/voxellinks 与计数器；返回 true。
// 约定：每个有建筑的体元在 voxellinks 中占连续 5 项：faceId 1..4 为墙面（属墙体实例），
//       faceId 5 为屋顶（属屋顶实例，instanceId = 墙体实例 + 1）；每项的 isValid 取自网格的
//       逐体元面有效标志；NanoVDB 中该格的值为这 5 项的首个序号。
//       每个放置点占用 2 个实例编号，n_modelmesh 一次增加 2（所有放置点共用同一对网格）。
bool Scene::createPrimObj_Building(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder, std::shared_ptr<VoxelebIO> &modelio, const Background& background) {
    // 步骤 1：规整绑定：单个绑定同时用于墙和屋顶，第二个绑定（如有）覆盖屋顶；位置来自文件（isdisFromFile）时读入并校验。
    preparePrimitiveBuilding(voxelEntity);

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;
    Shape shape = voxelEntity.shape;
    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    PrimMesh currentVoxelModelXYZ1;
    // 步骤 2：墙体网格：有高度栅格（TIF）时按栅格逐格建墙，否则按 shape 建长方体墙；
    //       随后转为 XZY 轴序（mark = 1 保留逐体元的面有效标志）。
    if (voxelEntity.isheightFromFile == 1) {
        currentVoxelModelXYZ1 = loader.createTriEntitiesFromTif_wall(voxelEntity.heightfile, modelio->voxelSize_XZY,modelio->stepsize_height);
    } else {
        currentVoxelModelXYZ1 = loader.createTriCube_wall(shape, modelio->stepsize_surface);
    }

    PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 1); // (1,1,0) => (1,0,1) with  height = 0
    currentVoxelModel1.meshId = n_modelmesh;
    meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
    MeshLink meshlink1{};
    meshlink1.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 0, "spectral");
    meshlink1.thermalId = mappedId(meshio->thermalNames, voxelEntity.thermalNames, 0, "thermal");
    meshlink1.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
    if (type == Type::VEGETATION) {
        // meshlink1.leafbioId = meshio->leafbioNames.find(propName)->second;
        meshlink1.bioId = mappedId(meshio->leafbioNames, voxelEntity.propNames, 0, "leaf biochemistry");
    } else if (type == Type::SOIL || type == Type::BUILDING) {
        //  meshlink1.soilsetId = meshio->soilsetNames.find(propName)->second;
        meshlink1.bioId = mappedId(meshio->soilsetNames, voxelEntity.propNames, 0, "soil property");
    }
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink1.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink1);

    PrimMesh currentVoxelModel2{};
    PrimMesh currentVoxelModelXYZ2;
    // 步骤 3：屋顶网格，来源规则同墙体；meshId = n_modelmesh + 1，MeshLink 用第 2 个绑定。
    if (voxelEntity.isheightFromFile == 1) {
        currentVoxelModelXYZ2 = loader.createTriEntitiesFromTif_roof(voxelEntity.heightfile, modelio->voxelSize_XZY,modelio->stepsize_height);
    } else {
        currentVoxelModelXYZ2 = loader.createTriCube_roof(shape, modelio->stepsize_surface);
    }

    currentVoxelModel2 = XYZ2XZY(currentVoxelModelXYZ2, 1); // (1,1,0) => (1,0,1) with  height = 0
    currentVoxelModel2.meshId = n_modelmesh + 1;
    meshio->primMeshes.emplace_back(currentVoxelModel2); //xzy

    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    MeshLink meshlink2{};
    meshlink2.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 1, "spectral");
    meshlink2.thermalId = mappedId(meshio->thermalNames, voxelEntity.thermalNames, 1, "thermal");
    meshlink2.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 1, "canopy");
    if (type == Type::VEGETATION) {
        // meshlink1.leafbioId = meshio->leafbioNames.find(propName)->second;
        meshlink2.bioId = mappedId(meshio->leafbioNames, voxelEntity.propNames, 1, "leaf biochemistry");
    } else if (type == Type::SOIL || type == Type::BUILDING) {
        //  meshlink1.soilsetId = meshio->soilsetNames.find(propName)->second;
        meshlink2.bioId = mappedId(meshio->soilsetNames, voxelEntity.propNames, 1, "soil property");
    }
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink2.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink2);


    // instance

    removeUnusedPrimitiveMeshes(voxelEntity, modelio);
    // 步骤 4：逐放置点建墙/屋顶实例（共用同一变换矩阵）并写体元。位置单位为米，
    //       水平坐标除以 stepsize_surface 得格点，高度 = 放置高度 + DEM 地面高度。
    for (int kinstance = 0; kinstance < voxelEntity.primDistributions.size(); kinstance++) {
        // voxel instance1��change postion,

        glm::ivec3 shift0;
        shift0 = {voxelEntity.primDistributions[kinstance].x / modelio->stepsize_surface,
                  (voxelEntity.primDistributions[kinstance].z + demHeightAboveMinimum(
                      background, voxelEntity.primDistributions[kinstance].x,
                      voxelEntity.primDistributions[kinstance].y)) / modelio->stepsize_surface,
                  voxelEntity.primDistributions[kinstance].y / modelio->stepsize_surface};


        ///-----------------------------------------------------------------------------
        /// Attention!!!!
        ///------------------------------------------------------------------------------
        glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                         floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

        const voxel_placement::Transform transform(voxelEntity.scales[kinstance], voxelEntity.rotations[kinstance]);
        if (!transform.identity()) {
            addTransformedBuilding(*modelio, acc, currentVoxelModel1, currentVoxelModel2,
                                   meshlink1, meshlink2, transform, shift0);
            continue;
        }
        const glm::mat4 mat = glm::translate(glm::mat4(1), glm::vec3(shift0 - semiRange));

        Instance instance1{};
        instance1.meshId = static_cast<uint32_t>(n_modelmesh);
        instance1.object2worldMatrix = mat;
        instance1.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance1);
        // voxel Instance Link
        InstanceLink instancelink1{};
        instancelink1.meshId = instance1.meshId;
        instanceio->instanceLinks.emplace_back(instancelink1);

        Instance instance2{};
        instance2.meshId = static_cast<uint32_t>(n_modelmesh + 1);
        instance2.object2worldMatrix = mat;
        instance2.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance2);
        // voxel Instance Link
        InstanceLink instancelink2{};
        instancelink2.meshId = instance2.meshId;
        instanceio->instanceLinks.emplace_back(instancelink2);


        // 保证每个体元都有面有效标志（缺失的补默认值），避免下面按下标访问越界。
        if (currentVoxelModel1.isValids.size() < currentVoxelModel1.voxelIds.size())
            currentVoxelModel1.isValids.resize(currentVoxelModel1.voxelIds.size());
        int isValid = 0;
        // 仅当墙/屋顶两个网格绑定齐全的建筑才写体元（preparePrimitiveBuilding 已保证 meshNames 为 2 项）。
        if ((voxelEntity.meshNames.size() == 2) && (voxelEntity.type == Type::BUILDING)) {

            for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
                // this is what we did in the shader;
                // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
                glm::ivec3 Id = shift0 + glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            // Keep primitive/base voxels inside the computational domain (see
            // the OBJ clipping path); out-of-range cells must not enter NanoVDB.
            if (!insideVoxelDomain(*modelio, Id)) continue;
                int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

                // the first bufferid;

                if (test < 0) {
                    ///-----------------------------------------------------------------------------
                    /// Attention!!!! only the first buffer is collected.
                    ///------------------------------------------------------------------------------

                    acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                    glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0


                    // 面 1..4：墙面，登记到墙体实例（n_instance）。
                    for (int kf = 0; kf < 4; kf++) {
                        VoxelLink voxelLink{};
                        voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                        voxelLink.instanceId = n_instance;
                        voxelLink.aeroId = 0;
                        voxelLink.faceId = kf+1; // center
                        voxelLink.isValid = currentVoxelModel1.isValids[kvoxel].values[kf]; // center
                        modelio->m_voxelio->voxellinks.emplace_back(voxelLink);

                        n_voxel++;
                        isValid = 1;
                    }

                    // 面 5：屋顶，登记到屋顶实例（n_instance + 1）。
                    for (int kf = 4; kf < 5; kf++) {
                        VoxelLink voxelLink{};
                        voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                        voxelLink.instanceId = n_instance + 1;
                        voxelLink.aeroId = 0;
                        voxelLink.faceId = kf+1; // center
                        voxelLink.isValid = currentVoxelModel1.isValids[kvoxel].values[kf];
                        modelio->m_voxelio->voxellinks.emplace_back(voxelLink);

                        n_voxel++;
                        isValid = 1;
                    }


                }

            }

            // 墙体与屋顶各占一个实例编号。该自增位于 if 条件内，但条件恒成立：本函数只由 type==BUILDING 的实体调用，
            // 且入口处 preparePrimitiveBuilding 已把 meshNames 补齐为 2 项（不是 1~2 项会抛异常），故实例编号不会失步。
            n_instance += 2;

        }



        //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
        //LOGI(info.c_str());
        // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
    }
    // All placements share the wall and roof meshes created once above.
    n_modelmesh = static_cast<int>(meshio->primMeshes.size());
    return true;
}

// 模块：VoxelEB 背景（地面/水面，可带 DEM）体元化，同时把场景尺寸等全局参数写入 modelio。
// 作用：1) 由 Background 填充 modelio 的场景尺寸/原点、体元网格尺寸（XZY 轴序）、步长、经纬度、
//       年份和时区；2) 生成背景网格（DEM 或平面）、MeshLink 与实例；3) 把背景体元写入 NanoVDB；
//       4) 读取叶面积密度（LAD）栅格。
// 输入：background（sceneSize 水平尺寸 m、stepsize_surface 水平步长 m、DEM/LAD 文件、绑定名）；
// 输出：modelio 全局参数，primMeshes/meshLinks/instances/instanceLinks/voxellinks，
//       surfio->lads；n_modelmesh/n_instance 各加 1；返回 true。
// 约定：体元坐标 XZY：第二轴为高度；背景体元位于高度格 0（DEM 时由网格给出），faceId = 5。
// 注意：该函数必须最先调用，后续实体依赖其写入的 voxelSize_XZY / stepsize_surface。
bool Scene::createPrimObj_Background(Background & background,nanovdb::GridBuilder<int32_t> &nanoBuilder, std::shared_ptr<VoxelebIO> &modelio){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    auto &surfio = modelio->m_surfio;


    // 步骤 1：写入场景全局参数；水平步长必须为有限正数，否则抛异常（避免除零）。
    //       体元数 = 场景尺寸 / 步长（整数截断），高度方向的体元数此处置 0，由实体决定。
    modelio->sceneSize_XYZ =  background.sceneSize;
    modelio->sceneOrigin_XYZ = background.sceneOrigin;
    if (!(background.stepsize_surface > 0.0f) || !std::isfinite(background.stepsize_surface))
        throw std::runtime_error("Background stepsize_surface must be a finite positive value: " +
                                 std::to_string(background.stepsize_surface));
    modelio->voxelSize_XZY = glm::ivec3(background.sceneSize.x / background.stepsize_surface,
                                        0,
                                        background.sceneSize.y / background.stepsize_surface);
    modelio->voxelOrigin_XZY = glm::ivec3(background.sceneOrigin.x / background.stepsize_surface,
                                          0,
                                          background.sceneOrigin.y / background.stepsize_surface);

    modelio->stepsize_surface = background.stepsize_surface;
    modelio->stepsize_height = background.stepsize_height;
    modelio->lat = background.lat;
    modelio->lon = background.lon;
    modelio->m_year = background.year;
    modelio->m_timezone = background.timezone;
//    modelio->stepsize_surface = 1.0;
    //modelio->n_surface = modelio->voxelSize_XZY.x * modelio->voxelSize_XZY.y;

    ///----------------------------------------------------------------
    /// From now on, using voxel space
    ///----------------------------------------------------------------

    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    /// ------------------------------------
    /// BACKGROUND mesh
    ///-------------------------------------

    VoxelDesigner loader;
    // 步骤 2：生成背景网格：有 DEM 文件时按 DEM 建高程体元面，否则按与 voxelSize_XZY 一致的整数格数建平面背景；再转为 XZY 轴序。
    PrimMesh bgModelXYZ;
    if ((background.isDEM == true) && (background.DEMFile != "")) {
        bgModelXYZ = createVoxelDemBackground(background, modelio->stepsize_surface);
    } else {
        // A5-2：使用与 voxelSize_XZY 相同的整数格数，避免非整除或浮点误差多出一圈越域地面体元。
        if (std::abs(modelio->sceneSize_XYZ.x - modelio->voxelSize_XZY.x * background.stepsize_surface) > 1.0e-4f ||
            std::abs(modelio->sceneSize_XYZ.y - modelio->voxelSize_XZY.z * background.stepsize_surface) > 1.0e-4f) {
            std::cerr << "stream-engine: warning: scene size (" << modelio->sceneSize_XYZ.x << " x "
                      << modelio->sceneSize_XYZ.y << " m) is not an exact multiple of stepsize "
                      << background.stepsize_surface << " m; truncated to "
                      << modelio->voxelSize_XZY.x << " x " << modelio->voxelSize_XZY.z << " cells\n";
        }
        bgModelXYZ = loader.createTriBackgroundGrid(modelio->voxelSize_XZY.x, modelio->voxelSize_XZY.z);
    }


    bgModelXYZ.meshId = n_modelmesh;
    PrimMesh bgModel = XYZ2XZY(bgModelXYZ);
    meshio->primMeshes.emplace_back(bgModel);

    // background model link
    // 背景 MeshLink：光谱必须存在；热属性缺失时回退 0 号（与实体路径不同，不告警）；
    // 冠层固定 0；bioId 水面用水体参数集，其余用土壤参数集。
    MeshLink bgMeshLink{};
    // DEFERRED[低] 错误处理: 背景热属性名未找到时静默取 0 号，与基元/OBJ 路径的 mappedId（会告警）不一致；建议：改用 mappedId。
    const auto thermalIt = meshio->thermalNames.find(background.bgThermalName);
    bgMeshLink.thermalId = thermalIt == meshio->thermalNames.end() ? 0 : thermalIt->second;
    bgMeshLink.canopyId = 0;
    std::string bgSpectralName = background.bgSpectralName;
    bgMeshLink.spectralId = requiredId(meshio->spectralNames, bgSpectralName, "spectral");
//    std::string bgThermalName;
//    int bgThermalIndex = 0;
//    if (fileio->m_pVoxelebXml->sensorxml.isTemperature == true)
//    {
//        bgThermalName = scenexml.background.bgThermalName;
//        bgThermalIndex = meshio->thermalNames.find(bgThermalName)->second;
//    }

    int bgCanopyindex = 0;
    //  std::string bgCanopyName = scenexml.background.canopyName;
    //  bgMeshLink.canopyId = meshio->canopyNames.find(bgCanopyName)->second;
    int bgPropIndex = 0;
    std::string bgPropName = background.bgPropName;
    if (background.type == Type::WATER) {
        bgPropIndex = requiredId(meshio->watersetNames, bgPropName, "water property");
    } else {
        bgPropIndex = requiredId(meshio->soilsetNames, bgPropName, "soil property");
    }
    bgMeshLink.bioId = bgPropIndex;
    bgMeshLink.type = static_cast<int>(background.type);
    bgMeshLink.angularEffectStrength = background.angularEffectStrength;
    meshio->meshLinks.emplace_back(bgMeshLink);

    /// ------------------------------------
    /// BACKGROUND instance
    /// Voxelsize is XZY
    /// iN cg space: (voxelsize.x - voxelsize.x/2, voxelsize.y, voxelsize.z - voxelsize.z/2)
    ///-------------------------------------
    // 步骤 3：背景实例：水平方向平移半个场景（四舍五入）使场景中心落在原点，
    // 竖向减去新建 loader 的默认值 0；createVoxelDemBackground 已按 DEM 最低高程归零，不改 loader.minElevation。
    Instance bgInstance{};
    bgInstance.meshId = static_cast<uint32_t>(n_modelmesh);
    glm::mat4 bgunit = glm::mat4(1.0f);
    // here for 0-9 will become -5 - 4
    glm::vec3 bgShift = glm::vec3{-floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0 - loader.minElevation,
                                  -floor(modelio->voxelSize_XZY.z / 2.0+0.5)};

//    glm::vec3 bgShift = glm::vec3{0,0,0};

    glm::vec3 bgScale = glm::vec3{1.0, 1.0, 1.0};
    glm::mat4 bgMat = glm::scale(bgunit, bgScale) * glm::translate(bgunit, bgShift);
    bgInstance.object2worldMatrix = bgMat;
    bgInstance.world2objectMatrix = glm::inverse(bgMat);
    instanceio->instances.emplace_back(bgInstance);


    // background instanceLink
    InstanceLink bgInstanceLink{};
    bgInstanceLink.meshId = bgInstance.meshId;
    instanceio->instanceLinks.emplace_back(bgInstanceLink);

    //--------------------------------------------
    // background voxelLink
    //--------------------------------------------
    // 步骤 4：背景体元写入 NanoVDB（仅写尚未占用且水平坐标在 [0, voxelSize_XZY) 内的格）；每格一个 VoxelLink，faceId = 5。
    for (int kvoxel = 0; kvoxel < bgModel.voxelIds.size(); kvoxel++) {
        glm::ivec3 voxelId = glm::ivec3(bgModel.voxelIds[kvoxel]);// + nvmath::vec3i(bgShift);
        // A5-2 兜底：拒绝水平越域背景体元进入 NanoVDB（平面背景 y=-1 合法，仅校验水平 x/z）。
        if (voxelId.x < 0 || voxelId.x >= modelio->voxelSize_XZY.x ||
            voxelId.z < 0 || voxelId.z >= modelio->voxelSize_XZY.z) {
            continue;
        }
        int test = acc.getValue(nanovdb::Coord(voxelId.x, voxelId.y, voxelId.z)); //(1,0,1)

        if (test < 0) {
            acc.setValue(nanovdb::Coord(voxelId.x, voxelId.y, voxelId.z), n_voxel);
            VoxelLink voxellink{};
            glm::ivec3 voxelId_ = glm::ivec3(voxelId.x * 1.0, voxelId.y * 1.0, voxelId.z * 1.0);
            voxellink.voxelId = voxelId_;
            voxellink.instanceId = n_instance;
            voxellink.faceId = 5;
            voxellink.isValid = 1;
            voxellink.aeroId = 0;

            voxelio->voxellinks.emplace_back(voxellink);
            n_voxel++;
        }
    }
    n_instance++;
    n_modelmesh++;


    // 步骤 5：2026-12-15：LAD 栅格（background.isLad / ladfile）改由三维栅格参数统一处理（surface_raster.h：重采样、
    //   nodata 回落，写逐体元 leafDensity，GPU 与原生 CPU 同一路径），这里不再读入（原路径从未接通，读失败会中止）；
    //   着色器的 lads 缓冲只放单个 0 占位（setting.islad 恒为 0）。
    surfio->lads.emplace_back(0);

    /// ------------------------------------
    ///  Divided  Background, Need to be provided
    ///-------------------------------------

    /// ------------------------------------
    ///  Divided  Background, Need to be provided
    ///-------------------------------------

    return true;
}

//-----------------------------------------------------------
//--- n_moxelmesh,n_instance,n_voxel
//--- primMeshes, meshlink, instance, instanceLink, nanovdb, voxellink
//------------------------------------------------------------

// 模块：VoxelRT（体元辐射传输）场景构建入口，流程与 VoxelEB 重载相同，数据来自 m_pVoxelrtXml。
// 输入：背景与基元实体列表；输出：voxellstio 中的 primMeshes / meshLinks / instances /
//       instanceLinks / voxellinks，以及写入体元序号的 NanoVDB 网格（空体元值 -1）。
// 区别：只分派植被（单形状/形状文件）与建筑；没有 VoxelEB 版本中的水体（Type::WATER）分支，
//       基元的 bioId（叶生化/土壤/水体参数集）也不在此处绑定。
bool Scene::createPrimObjScene(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelrtIO> &voxellstio) {


    auto &scenexml = fileio->m_pVoxelrtXml->scenexml;
    auto &voxellstxml = fileio->m_pVoxelrtXml;
    auto &meshio = voxellstio->m_meshio;
    auto &instanceio = voxellstio->m_instanceio;
    auto &voxelio = voxellstio->m_voxelio;
    auto &background = fileio->m_pVoxelrtXml->scenexml.background;
    nanovdb::GridBuilder<int32_t> nanoBuilder(-1);
    HexMixAccumulator hexMixtures;


    /// ------------------------------------
    /// Background
    ///-------------------------------------
    // 步骤 1：先建背景体元（同时写入场景尺寸、步长等全局参数）。
    createPrimObj_Background(background, nanoBuilder, voxellstio);

    /// ------------------------------------
    /// voxel Components
    ///-------------------------------------
    for (int kVoxelModel = 0; kVoxelModel < scenexml.primEntities.size(); kVoxelModel++)
    {
        // 步骤 2：逐基元实体建体元；voxelizeFromObj 的实体走 OBJ 三角网体素化路径，其余按类型处理。
        auto &voxelEntity = scenexml.primEntities[kVoxelModel];
        // 本实体新增网格的微波/主动传感器表面类别（按网格顺序；多出的网格取最后一个）。
        const std::size_t firstMeshLink = voxellstio->m_meshio->meshLinks.size();
        struct KindRecorder {
            const PrimEntity& entity; MeshIO& meshio; std::size_t first;
            ~KindRecorder() {
                meshio.microwaveKinds.resize(first, -2);
                for (std::size_t m = first; m < meshio.meshLinks.size(); ++m)
                    meshio.microwaveKinds.push_back(entity.microwaveKinds.empty() ? -2
                        : entity.microwaveKinds[std::min(m - first, entity.microwaveKinds.size() - 1)]);
            }
        } recordKinds{voxelEntity, *voxellstio->m_meshio, firstMeshLink};

        if (voxelEntity.voxelizeFromObj) {
            createObjFilledVoxels(this, voxelEntity, nanoBuilder, voxellstio,
                                  background,
                                  voxellstio->heterogeneousVoxel
                                      ? &hexMixtures : nullptr);
            continue;
        }


        if (voxelEntity.type == Type::VEGETATION)
        {
            if(voxelEntity.isshapeFromFile == true)
            {
                createPrimObj_Crowns(voxelEntity, nanoBuilder, voxellstio, background);
            }else {
                createPrimObj_Crown(voxelEntity, nanoBuilder, voxellstio, background);
            }
        }else if(voxelEntity.type == Type::BUILDING)
        {
            createPrimObj_Building(voxelEntity, nanoBuilder, voxellstio, background);
        }

    }
    // 步骤 3：异质体元模式下，合并各实体累积的体元内多类别混合信息，最后导出 NanoVDB 网格句柄。
    if (voxellstio->heterogeneousVoxel) {
        finalizeHexMixtures(hexMixtures, voxellstio);
    }
    voxellstio->m_voxelio->nanoHandle = nanoBuilder.getHandle<>();


    return true;
}

// 模块：VoxelRT 基元“单一形状”实体（树冠/火雾等）的体元化，逻辑与 VoxelEB 的 Crown 相同。
// 作用：由 voxelEntity.shape 生成基元网格，登记网格与 MeshLink，对每个放置点生成实例并把
//       形状内体元写入 NanoVDB 网格（值 = 体元序号，-1 表示空；先到先得，不覆盖）。
// 输入/输出/坐标约定：同 VoxelEB 版本；区别是此处不设置 MeshLink 的 bioId（见入口说明）。
bool Scene::createPrimObj_Crown(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder,std::shared_ptr<VoxelrtIO> &modelio, const Background& background){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;
    Shape shape = voxelEntity.shape;
    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    // 步骤 1：生成形状网格并转为 XZY 轴序，登记为新的 primMesh 与 MeshLink（绑定缺失的规则同 VoxelEB）。
    // A5-6：不支持的形状类型或零尺寸生成的空网格不注册进 primMeshes（避免空 BLAS 崩溃），告警后跳过该实体。
    if (shape.shapetype != ShapeType::CUBE && shape.shapetype != ShapeType::ELLIPSOID) {
        std::cerr << "stream-engine: warning: primitive crown \"" << modelName
                  << "\" uses unsupported shape type " << static_cast<int>(shape.shapetype)
                  << " (only 0=CUBE, 1=ELLIPSOID supported); skipped\n";
        return true;
    }
    PrimMesh currentVoxelModelXYZ1;
    currentVoxelModelXYZ1 = loader.createTriEntity(shape, modelio->stepsize_surface);
    if (currentVoxelModelXYZ1.vertices.empty() || currentVoxelModelXYZ1.indices.empty()) {
        std::cerr << "stream-engine: warning: primitive crown \"" << modelName
                  << "\" produced an empty mesh (check non-positive dimensions); skipped\n";
        return true;
    }
    PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 0); // (1,1,0) => (1,0,1) with  height = 0
    currentVoxelModel1.meshId = n_modelmesh;
    meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
    MeshLink meshlink1{};
    meshlink1.spectralId = requiredMappedId(meshio->spectralNames,
                                    voxelEntity.spectralNames, 0, "spectral");
    meshlink1.thermalId = mappedId(meshio->thermalNames,
                                   voxelEntity.thermalNames, 0, "thermal");
    meshlink1.canopyId = type == Type::WATER ? 0 :
        mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
    // 2026-12-08 参数统一：VoxelRT 基元与 OBJ 同样读取绑定土壤，不能默认取 0 号材质的含水量。
    if (type == Type::SOIL)
        meshlink1.bioId = mappedId(meshio->soilsetNames, voxelEntity.propNames, 0, "soil property");
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink1.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink1);

    // 参与介质的 structureType 编码与 fileio.cpp 一致：2 为火焰/烟，3 为雾。
    const Canopy* mediumCanopy = meshlink1.canopyId >= 0 &&
        static_cast<size_t>(meshlink1.canopyId) < meshio->canopies.size()
        ? &meshio->canopies[meshlink1.canopyId] : nullptr;
    const bool isParticipatingMedium = mediumCanopy != nullptr &&
        (mediumCanopy->structureType == 2 || mediumCanopy->structureType == 3);



    preparePrimitiveCrown(voxelEntity);
    removeUnusedPrimitiveMeshes(voxelEntity, modelio);
    // 步骤 3：逐放置点建实例并插入体元；没有新增任何体元的实例随后被撤销。
    for (int kinstance = 0; kinstance < voxelEntity.primDistributions.size(); kinstance++) {
        // voxel instance1��change postion,

        const glm::vec3 placement = voxelEntity.primDistributions[kinstance];
        // Fire and fog positions are specified by horizontal centre and bottom
        // height. Primitive voxel geometry starts at its minimum corner.
        const float originX = placement.x -
            (isParticipatingMedium ? shape.length * 0.5f : 0.0f);
        const float originGroundY = placement.y -
            (isParticipatingMedium ? shape.width * 0.5f : 0.0f);
        // 参与介质的放置点是水平中心，需减去半个形状尺寸得到最小角点；其他基元放置点即最小角点。
        // shift0 为 XZY 轴序的整数格点位移（水平、高度、水平）。
        glm::ivec3 shift0;
        // DEFERRED[中] 数值: float→int 隐式截断是向零取整，负坐标（如火/雾中心减半宽后 originX<0）会偏移一格，与 OBJ 路径使用的 std::floor 不一致；且 placement.z 与 DEM 高度相加后按 stepsize_surface 而非 stepsize_height 换算；建议：显式 std::floor，高度轴使用 stepsize_height。
        shift0 = {originX / modelio->stepsize_surface,
                  (placement.z + demHeightAboveMinimum(
                      background, placement.x, placement.y)) / modelio->stepsize_surface,
                  originGroundY / modelio->stepsize_surface};

        ///-----------------------------------------------------------------------------
        ///
        ///------------------------------------------------------------------------------
        // semiRange 为四舍五入的场景水平半宽（格数）。无旋转缩放时，实例平移用 shift0 − semiRange 居中；
        // NanoVDB 仍以场景边界为水平起点，格键为 shift0 + localVoxel，不减半宽。
        glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                         floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

        const voxel_placement::Transform transform(voxelEntity.scales[kinstance], voxelEntity.rotations[kinstance]);
        if (!transform.identity()) {
            if (isParticipatingMedium)
                throw std::runtime_error("A fire/fog primitive cannot be rotated or scaled: " + voxelEntity.primitiveName);
            addTransformedCrown(*modelio, acc, currentVoxelModel1, meshlink1, transform, shift0);
            continue;
        }
        const glm::mat4 mat = glm::translate(glm::mat4(1), glm::vec3(shift0 - semiRange));

        Instance instance1{};
        instance1.meshId = static_cast<uint32_t>(n_modelmesh);
        instance1.object2worldMatrix = mat;
        instance1.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance1);
        // voxel Instance Link
        InstanceLink instancelink1{};
        instancelink1.meshId = instance1.meshId;
        instanceio->instanceLinks.emplace_back(instancelink1);


        int isValid = 0;
        int insertedVoxelCount = 0;
        int occupiedVoxelCount = 0;
        int mediumVoxelCount = 0;

        // 逐体元写入 NanoVDB：网格值 < 0 表示该格尚未被占用，写入新体元序号 n_voxel 并登记 VoxelLink；
        // 已被占用的格保持原值。参与介质只保留落在介质形状内的体元。
        for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
            // this is what we did in the shader;
            // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
            const glm::ivec3 localVoxel = glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            if (isParticipatingMedium &&
                !keepParticipatingMediumVoxel(*mediumCanopy, localVoxel, shape,
                                              modelio->stepsize_surface)) continue;
            if (isParticipatingMedium) mediumVoxelCount++;
            glm::ivec3 Id = shift0 + localVoxel;
            // Primitive/base entities must be clipped to [0,N) exactly like
            // the OBJ path; otherwise out-of-domain cells enter NanoVDB and
            // periodic wrap maps them onto unrelated cells.
            if (!insideVoxelDomain(*modelio, Id)) continue;
            int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

            // the first bufferid;

            if (test < 0) {

                acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0

                VoxelLink voxelLink{};
                voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                voxelLink.instanceId = n_instance;
                voxelLink.aeroId = 0;
                voxelLink.faceId = 0; // center
                voxelLink.isValid = 1; // center
                modelio->m_voxelio->voxellinks.emplace_back(voxelLink);
                n_voxel++;
                isValid = 1;
                insertedVoxelCount++;

            } else if (isParticipatingMedium) {
                occupiedVoxelCount++;
            }
        }
        if (isParticipatingMedium) {
            std::cout << "Participating medium voxelization: "
                      << voxelEntity.primitiveName
                      << " placement=" << kinstance
                      << " candidates=" << currentVoxelModel1.voxelIds.size()
                      << " medium-shape=" << mediumVoxelCount
                      << " inserted=" << insertedVoxelCount
                      << " occupied=" << occupiedVoxelCount << '\n';
        }
        // 该放置点没有写入任何新体元（全部被占用或被裁掉）：撤销刚创建的实例，不计入 n_instance。
        if (isValid == 0) {
            instanceio->instances.pop_back();
            instanceio->instanceLinks.pop_back();
            continue;
        }

        n_instance++;

        //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
        //LOGI(info.c_str());
        // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
    }
    n_modelmesh = static_cast<int>(meshio->primMeshes.size());
    return true;
}

// 模块：VoxelRT 基元“形状文件”实体（逐行一棵树冠/一个形状）的体元化，逻辑与 VoxelEB 的 Crowns 相同。
// 作用：读 voxelEntity.shapefile，每行定义一个形状，各自生成基元网格、MeshLink 和一个实例，
//       并把形状内体元写入 NanoVDB 网格（值 = 体元序号，-1 表示空；先到先得，不覆盖）。
// 输入：形状文件行 = 形状类型 高 宽 长 x y z（至少 7 列），位置单位为米；输出与约定同 VoxelEB 版本。
// 区别：不设置 MeshLink 的 bioId（相关代码已被注释掉）。
bool Scene::createPrimObj_Crowns(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder,std::shared_ptr<VoxelrtIO> &modelio, const Background& background){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;

    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    // Rows: shapeType height width length x y z [scale rotation (unused)].
    size_t skippedShapeRows = 0;
    // 步骤 1：读入并校验形状文件；有非数值行或列数不足时立即报错。
    const auto shapeRows = Utils::readNumericRows(voxelEntity.shapefile, "crown shape file", skippedShapeRows);
    if (skippedShapeRows > 0)
        throw std::runtime_error("Crown shape file has non-numeric rows: " + voxelEntity.shapefile);
    for (const auto& row : shapeRows) {
        if (row.size() < 7)
            throw std::runtime_error("Crown shape rows need 7 columns (type height width length x y z): " + voxelEntity.shapefile);
    }

    // 步骤 2：逐行建形状：校验字段 → 生成网格 → 登记 MeshLink → 放置实例并写体元。
    // A5-6（健壮优先）：非法形状类型（仅 0/1 支持）或非正尺寸/空网格的行跳过并计数告警，不再整次中止或注册空 BLAS。
    size_t skippedInvalidShapes = 0;
    for (size_t k = 0; k < shapeRows.size(); k++) {
        const auto& row = shapeRows[k];

        const int shapeTypeInt = std::isfinite(row[0]) ? static_cast<int>(row[0]) : -1;
        if (!std::isfinite(row[0]) || (shapeTypeInt != 0 && shapeTypeInt != 1) ||
            !(row[1] > 0.0f) || !(row[2] > 0.0f) || !(row[3] > 0.0f) ||
            !std::isfinite(row[1]) || !std::isfinite(row[2]) || !std::isfinite(row[3])) {
            ++skippedInvalidShapes;
            continue;
        }
        Shape shape = Shape{ShapeType(shapeTypeInt), row[1], row[2], row[3], {row[4], row[5], row[6]}};


        PrimMesh currentVoxelModelXYZ1;
        currentVoxelModelXYZ1 = loader.createTriEntity(shape, modelio->stepsize_surface);
        if (currentVoxelModelXYZ1.vertices.empty() || currentVoxelModelXYZ1.indices.empty()) {
            ++skippedInvalidShapes;
            continue;
        }
        PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 1); // (1,1,0) => (1,0,1) with  height = 0
        currentVoxelModel1.meshId = n_modelmesh;
        meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
        std::string meshName1 = voxelEntity.meshNames.empty()
            ? voxelEntity.primitiveName : voxelEntity.meshNames.front();
        std::string propName1 = voxelEntity.propNames.empty()
            ? std::string() : voxelEntity.propNames.front();
        MeshLink meshlink1{};
        meshlink1.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 0, "spectral");
        // 形状文件路径不读取热属性绑定，固定使用 0 号热属性条目。
        meshlink1.thermalId = 0;
        meshlink1.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
        if (type == Type::SOIL)
            meshlink1.bioId = idOrZeroWarn(meshio->soilsetNames, propName1, "soil property");
        //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
        meshlink1.type = (int) type;
        meshio->meshLinks.emplace_back(meshlink1);

        // instance


        // 步骤 3：每个形状只有一个实例（位置取自形状行的 x y z，水平位置叠加 DEM 地面高度）。
        for (int kinstance = 0; kinstance < 1; kinstance++) {
            // voxel instance1��change postion,

            glm::ivec3 shift0;
            shift0 = {shape.pos.x / modelio->stepsize_surface,
                      (shape.pos.z + demHeightAboveMinimum(background, shape.pos.x, shape.pos.y)) / modelio->stepsize_surface,
                      shape.pos.y / modelio->stepsize_surface};

            ///-----------------------------------------------------------------------------
            /// Attention!!!!
            ///------------------------------------------------------------------------------
            glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                             floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

            // 形状文件不支持缩放/旋转（第 8、9 列即使存在也不使用）。
            float scale0 = 1;
            float angle0 = 0;
            glm::vec3 shift = glm::vec3(shift0) - glm::vec3(semiRange);  // (5,0,5)

            //
            glm::mat4 unit = glm::mat4(1.0f);
            glm::vec3 scale = glm::vec3(scale0);
            glm::mat4 angle = glm::rotate(unit, glm::radians(angle0), glm::vec3(0.0, 1.0, 0.0));
            glm::mat4 mat = glm::scale(unit, scale) * glm::translate(unit, shift);

            Instance instance1{};
            instance1.meshId = static_cast<uint32_t>(n_modelmesh);
            instance1.object2worldMatrix = mat;
            instance1.world2objectMatrix = glm::inverse(mat);
            instanceio->instances.emplace_back(instance1);
            // voxel Instance Link
            InstanceLink instancelink1{};
            instancelink1.meshId = instance1.meshId;
            instanceio->instanceLinks.emplace_back(instancelink1);


            int isValid = 0;

            for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
                // this is what we did in the shader;
                // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
                glm::ivec3 Id = shift0 + glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            // Keep primitive/base voxels inside the computational domain (see
            // the OBJ clipping path); out-of-range cells must not enter NanoVDB.
            if (!insideVoxelDomain(*modelio, Id)) continue;
                int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

                // the first bufferid;

                if (test < 0) {

                    acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                    glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0

                    VoxelLink voxelLink{};
                    voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                    voxelLink.instanceId = n_instance;
                    voxelLink.aeroId = 0;
                    voxelLink.faceId = 0; // center
                    voxelLink.isValid = 1; // center
                    modelio->m_voxelio->voxellinks.emplace_back(voxelLink);
                    n_voxel++;
                    isValid = 1;

                }
            }
            if (isValid == 0) {
                instanceio->instances.pop_back();
                instanceio->instanceLinks.pop_back();
                continue;
            }

            n_instance++;

            //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
            //LOGI(info.c_str());
            // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
        }
        n_modelmesh++;
    }
    if (skippedInvalidShapes > 0) {
        std::cerr << "stream-engine: warning: skipped " << skippedInvalidShapes
                  << " crown shape row(s) with unsupported type or non-positive/empty geometry in "
                  << voxelEntity.shapefile << '\n';
    }
    return true;
}

// 模块：VoxelRT 基元建筑的体元化（墙体 + 屋顶两套网格），逻辑与 VoxelEB 的 Building 相同。
// 作用：生成墙体/屋顶网格（形状来自 shape 或高度栅格 heightfile），登记两个 MeshLink
//       （绑定序号 0 = 墙，1 = 屋顶），对每个放置点创建墙/屋顶两个实例并写 NanoVDB 体元。
// 约定：每个有建筑的体元在 voxellinks 中占连续 5 项：faceId 1..4 为墙面（墙体实例），
//       faceId 5 为屋顶（实例 = 墙体实例 + 1）；NanoVDB 中该格的值为这 5 项的首个序号；
//       每个放置点占用 2 个实例编号，n_modelmesh 一次增加 2。区别：不设置 MeshLink 的 bioId。
bool Scene::createPrimObj_Building(PrimEntity & voxelEntity,nanovdb::GridBuilder<int32_t> &nanoBuilder, std::shared_ptr<VoxelrtIO> &modelio, const Background& background) {
    // 步骤 1：规整绑定：单个绑定同时用于墙和屋顶，第二个绑定（如有）覆盖屋顶；
    //       位置来自文件（isdisFromFile）时读入并校验。
    preparePrimitiveBuilding(voxelEntity);

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    VoxelDesigner loader;
    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    std::string modelName = voxelEntity.primitiveName;
    Type type = voxelEntity.type;
    Shape shape = voxelEntity.shape;
    //meshio->types[0] = voxelEntity.types[0];
    // std::string aeroName = voxelEntity.aeroNames[0];


    PrimMesh currentVoxelModelXYZ1;
    // 步骤 2：墙体网格：有高度栅格（TIF）时按栅格逐格建墙，否则按 shape 建长方体墙；
    //       随后转为 XZY 轴序（mark = 1 保留逐体元的面有效标志）。
    if (voxelEntity.isheightFromFile == 1) {
        currentVoxelModelXYZ1 = loader.createTriEntitiesFromTif_wall(voxelEntity.heightfile, modelio->voxelSize_XZY,modelio->stepsize_height);
    } else {
        currentVoxelModelXYZ1 = loader.createTriCube_wall(shape, modelio->stepsize_surface);
    }

    PrimMesh currentVoxelModel1 = XYZ2XZY(currentVoxelModelXYZ1, 1); // (1,1,0) => (1,0,1) with  height = 0
    currentVoxelModel1.meshId = n_modelmesh;
    meshio->primMeshes.emplace_back(currentVoxelModel1); //xzy
    MeshLink meshlink1{};
    meshlink1.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 0, "spectral");
    meshlink1.thermalId = mappedId(meshio->thermalNames, voxelEntity.thermalNames, 0, "thermal");
    meshlink1.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 0, "canopy");
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink1.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink1);

    PrimMesh currentVoxelModel2{};
    PrimMesh currentVoxelModelXYZ2;
    // 步骤 3：屋顶网格，来源规则同墙体；meshId = n_modelmesh + 1，MeshLink 用第 2 个绑定。
    if (voxelEntity.isheightFromFile == 1) {
        currentVoxelModelXYZ2 = loader.createTriEntitiesFromTif_roof(voxelEntity.heightfile, modelio->voxelSize_XZY,modelio->stepsize_height);
    } else {
        currentVoxelModelXYZ2 = loader.createTriCube_roof(shape, modelio->stepsize_surface);
    }

    currentVoxelModel2 = XYZ2XZY(currentVoxelModelXYZ2, 1); // (1,1,0) => (1,0,1) with  height = 0
    currentVoxelModel2.meshId = n_modelmesh + 1;
    meshio->primMeshes.emplace_back(currentVoxelModel2); //xzy

    /// ------------------------------------
    /// voxel model/mesh
    ///-------------------------------------
    MeshLink meshlink2{};
    meshlink2.spectralId = requiredMappedId(meshio->spectralNames, voxelEntity.spectralNames, 1, "spectral");
    meshlink2.thermalId = mappedId(meshio->thermalNames, voxelEntity.thermalNames, 1, "thermal");
    meshlink2.canopyId = mappedId(meshio->canopyNames, voxelEntity.canopyNames, 1, "canopy");
    //  meshlink1.aeroId = meshio->aeroNames.find(aeroName)->second;
    meshlink2.type = (int) type;
    meshio->meshLinks.emplace_back(meshlink2);


    // instance

    removeUnusedPrimitiveMeshes(voxelEntity, modelio);
    // 步骤 4：逐放置点建墙/屋顶实例（共用同一变换矩阵）并写体元。位置单位为米，
    //       水平坐标除以 stepsize_surface 得格点，高度 = 放置高度 + DEM 地面高度。
    for (int kinstance = 0; kinstance < voxelEntity.primDistributions.size(); kinstance++) {
        // voxel instance1��change postion,

        glm::ivec3 shift0;
        shift0 = {voxelEntity.primDistributions[kinstance].x / modelio->stepsize_surface,
                  (voxelEntity.primDistributions[kinstance].z + demHeightAboveMinimum(
                      background, voxelEntity.primDistributions[kinstance].x,
                      voxelEntity.primDistributions[kinstance].y)) / modelio->stepsize_surface,
                  voxelEntity.primDistributions[kinstance].y / modelio->stepsize_surface};


        ///-----------------------------------------------------------------------------
        /// Attention!!!!
        ///------------------------------------------------------------------------------
        glm::ivec3 semiRange = glm::vec3{floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0,
                                         floor(modelio->voxelSize_XZY.z / 2.0+0.5)};;

        const voxel_placement::Transform transform(voxelEntity.scales[kinstance], voxelEntity.rotations[kinstance]);
        if (!transform.identity()) {
            addTransformedBuilding(*modelio, acc, currentVoxelModel1, currentVoxelModel2,
                                   meshlink1, meshlink2, transform, shift0);
            continue;
        }
        const glm::mat4 mat = glm::translate(glm::mat4(1), glm::vec3(shift0 - semiRange));

        Instance instance1{};
        instance1.meshId = static_cast<uint32_t>(n_modelmesh);
        instance1.object2worldMatrix = mat;
        instance1.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance1);
        // voxel Instance Link
        InstanceLink instancelink1{};
        instancelink1.meshId = instance1.meshId;
        instanceio->instanceLinks.emplace_back(instancelink1);

        Instance instance2{};
        instance2.meshId = static_cast<uint32_t>(n_modelmesh + 1);
        instance2.object2worldMatrix = mat;
        instance2.world2objectMatrix = glm::inverse(mat);
        instanceio->instances.emplace_back(instance2);
        // voxel Instance Link
        InstanceLink instancelink2{};
        instancelink2.meshId = instance2.meshId;
        instanceio->instanceLinks.emplace_back(instancelink2);


        // 保证每个体元都有面有效标志（缺失的补默认值），避免下面按下标访问越界。
        if (currentVoxelModel1.isValids.size() < currentVoxelModel1.voxelIds.size())
            currentVoxelModel1.isValids.resize(currentVoxelModel1.voxelIds.size());
        int isValid = 0;
        // 仅当墙/屋顶两个网格绑定齐全的建筑才写体元（preparePrimitiveBuilding 已保证 meshNames 为 2 项）。
        if ((voxelEntity.meshNames.size() == 2) && (voxelEntity.type == Type::BUILDING)) {

            for (int kvoxel = 0; kvoxel < currentVoxelModel1.voxelIds.size(); kvoxel++) {
                // this is what we did in the shader;
                // glm::ivec3 pos =  mat * glm::vec4(currentVoxelModel.voxelIds[kvoxel],1.0);
                glm::ivec3 Id = shift0 + glm::ivec3(currentVoxelModel1.voxelIds[kvoxel]);
            // Keep primitive/base voxels inside the computational domain (see
            // the OBJ clipping path); out-of-range cells must not enter NanoVDB.
            if (!insideVoxelDomain(*modelio, Id)) continue;
                int test = acc.getValue(nanovdb::Coord(Id.x, Id.y, Id.z));

                // the first bufferid;

                if (test < 0) {
                    ///-----------------------------------------------------------------------------
                    /// Attention!!!! only the first buffer is collected.
                    ///------------------------------------------------------------------------------

                    acc.setValue(nanovdb::Coord(Id.x, Id.y, Id.z), n_voxel);
                    glm::ivec3 voxelPos = glm::ivec3(Id.x * 1.0, Id.y * 1.0, Id.z * 1.0);  //(5,0,5) with height = 0


                    // 面 1..4：墙面，登记到墙体实例（n_instance）。
                    for (int kf = 0; kf < 4; kf++) {
                        VoxelLink voxelLink{};
                        voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                        voxelLink.instanceId = n_instance;
                        voxelLink.aeroId = 0;
                        voxelLink.faceId = kf+1; // center
                        voxelLink.isValid = currentVoxelModel1.isValids[kvoxel].values[kf]; // center
                        modelio->m_voxelio->voxellinks.emplace_back(voxelLink);

                        n_voxel++;
                        isValid = 1;
                    }

                    // 面 5：屋顶，登记到屋顶实例（n_instance + 1）。
                    for (int kf = 4; kf < 5; kf++) {
                        VoxelLink voxelLink{};
                        voxelLink.voxelId = voxelPos;          //(5,0,5) with height = 0
                        voxelLink.instanceId = n_instance + 1;
                        voxelLink.aeroId = 0;
                        voxelLink.faceId = kf+1; // center
                        voxelLink.isValid = currentVoxelModel1.isValids[kvoxel].values[kf];
                        modelio->m_voxelio->voxellinks.emplace_back(voxelLink);

                        n_voxel++;
                        isValid = 1;
                    }


                }

            }

            // 墙体与屋顶各占一个实例编号。该自增位于 if 条件内，但条件恒成立：本函数只由 type==BUILDING 的实体调用，
            // 且入口处 preparePrimitiveBuilding 已把 meshNames 补齐为 2 项（不是 1~2 项会抛异常），故实例编号不会失步。
            n_instance += 2;

        }



        //std::string info = "voxel entity " + std::to_string(kVoxelModel) + " done.\n";
        //LOGI(info.c_str());
        // float tt = acc.getValue(nanovdb::Coord(24, 0, 24));
    }
    // All placements share the wall and roof meshes created once above.
    n_modelmesh = static_cast<int>(meshio->primMeshes.size());
    return true;
}

// 模块：VoxelRT 背景（地面/水面，可带 DEM）体元化，同时把场景尺寸等全局参数写入 modelio。
// 作用与 VoxelEB 的 createPrimObj_Background 相同：写全局参数、建背景网格/MeshLink/实例、
//       把背景体元写入 NanoVDB（faceId = 5）、读取 LAD 栅格；n_modelmesh/n_instance 各加 1。
// 区别：热属性和 bioId（水体/土壤参数集）名称找不到时静默取 0 号，而 VoxelEB 版本对 bioId
//       缺失会抛异常。必须在其他实体之前调用。
bool Scene::createPrimObj_Background(Background & background,nanovdb::GridBuilder<int32_t> &nanoBuilder, std::shared_ptr<VoxelrtIO> &modelio){

    auto acc = nanoBuilder.getAccessor();
    auto &meshio = modelio->m_meshio;
    auto &instanceio = modelio->m_instanceio;
    auto &voxelio = modelio->m_voxelio;
    auto &surfio = modelio->m_surfio;


    // 步骤 1：写入场景全局参数；水平步长必须为有限正数，否则抛异常（避免除零）。
    //       体元数 = 场景尺寸 / 步长（整数截断），高度方向的体元数此处置 0，由实体决定。
    modelio->sceneSize_XYZ =  background.sceneSize;
    modelio->sceneOrigin_XYZ = background.sceneOrigin;
    if (!(background.stepsize_surface > 0.0f) || !std::isfinite(background.stepsize_surface))
        throw std::runtime_error("Background stepsize_surface must be a finite positive value: " +
                                 std::to_string(background.stepsize_surface));
    modelio->voxelSize_XZY = glm::ivec3(background.sceneSize.x / background.stepsize_surface,
                                        0,
                                        background.sceneSize.y / background.stepsize_surface);
    modelio->voxelOrigin_XZY = glm::ivec3(background.sceneOrigin.x / background.stepsize_surface,
                                          0,
                                          background.sceneOrigin.y / background.stepsize_surface);

    modelio->stepsize_surface = background.stepsize_surface;
    modelio->stepsize_height = background.stepsize_height;
    modelio->lat = background.lat;
    modelio->lon = background.lon;
    modelio->m_year = background.year;
    modelio->m_timezone = background.timezone;
//    modelio->stepsize_surface = 1.0;
    //modelio->n_surface = modelio->voxelSize_XZY.x * modelio->voxelSize_XZY.y;

    ///----------------------------------------------------------------
    /// From now on, using voxel space
    ///----------------------------------------------------------------

    int &n_modelmesh = modelio->n_modelmesh;
    int &n_instance = modelio->n_instance;
    int &n_voxel = modelio->n_voxel;

    /// ------------------------------------
    /// BACKGROUND mesh
    ///-------------------------------------

    VoxelDesigner loader;
    // 步骤 2：生成背景网格：有 DEM 文件时按 DEM 建高程体元面，否则按与 voxelSize_XZY 一致的整数格数建平面背景；再转为 XZY 轴序。
    PrimMesh bgModelXYZ;
    if ((background.isDEM == true) && (background.DEMFile != "")) {
        bgModelXYZ = createVoxelDemBackground(background, modelio->stepsize_surface);
    } else {
        // A5-2：使用与 voxelSize_XZY 相同的整数格数，避免非整除或浮点误差多出一圈越域地面体元。
        if (std::abs(modelio->sceneSize_XYZ.x - modelio->voxelSize_XZY.x * background.stepsize_surface) > 1.0e-4f ||
            std::abs(modelio->sceneSize_XYZ.y - modelio->voxelSize_XZY.z * background.stepsize_surface) > 1.0e-4f) {
            std::cerr << "stream-engine: warning: scene size (" << modelio->sceneSize_XYZ.x << " x "
                      << modelio->sceneSize_XYZ.y << " m) is not an exact multiple of stepsize "
                      << background.stepsize_surface << " m; truncated to "
                      << modelio->voxelSize_XZY.x << " x " << modelio->voxelSize_XZY.z << " cells\n";
        }
        bgModelXYZ = loader.createTriBackgroundGrid(modelio->voxelSize_XZY.x, modelio->voxelSize_XZY.z);
    }


    bgModelXYZ.meshId = n_modelmesh;
    PrimMesh bgModel = XYZ2XZY(bgModelXYZ);
    meshio->primMeshes.emplace_back(bgModel);

    // background model link
    // 背景 MeshLink：光谱必须存在；热属性缺失时回退 0 号（不告警）；水体/土壤参数集缺失时回退 0 号并告警一次
    // （VoxelEB 对该绑定缺失会抛异常；此处为兼容旧工程保持回退，不改结果）；冠层固定 0。
    MeshLink bgMeshLink{};
    std::string bgThermalName = background.bgThermalName;
    bgMeshLink.thermalId =  idOrZero(meshio->thermalNames, bgThermalName);
    bgMeshLink.canopyId = 0;
    std::string bgSpectralName = background.bgSpectralName;
    bgMeshLink.spectralId = requiredId(meshio->spectralNames, bgSpectralName, "spectral");
//    std::string bgThermalName;
//    int bgThermalIndex = 0;
//    if (fileio->m_pVoxelebXml->sensorxml.isTemperature == true)
//    {
//        bgThermalName = scenexml.background.bgThermalName;
//        bgThermalIndex = meshio->thermalNames.find(bgThermalName)->second;
//    }

    int bgCanopyindex = 0;
    //  std::string bgCanopyName = scenexml.background.canopyName;
    //  bgMeshLink.canopyId = meshio->canopyNames.find(bgCanopyName)->second;
    int bgPropIndex = 0;
    std::string bgPropName = background.bgPropName;
    if (background.type == Type::WATER) {
        bgPropIndex = idOrZeroWarn(meshio->watersetNames, bgPropName, "water property");
    } else {
        bgPropIndex = idOrZeroWarn(meshio->soilsetNames, bgPropName, "soil property");
    }
    bgMeshLink.bioId = bgPropIndex;
    bgMeshLink.type = static_cast<int>(background.type);
    bgMeshLink.angularEffectStrength = background.angularEffectStrength;
    meshio->meshLinks.emplace_back(bgMeshLink);

    /// ------------------------------------
    /// BACKGROUND instance
    /// Voxelsize is XZY
    /// iN cg space: (voxelsize.x - voxelsize.x/2, voxelsize.y, voxelsize.z - voxelsize.z/2)
    ///-------------------------------------
    // 步骤 3：背景实例：水平方向平移半个场景（四舍五入）使场景中心落在原点，
    // 竖向减去新建 loader 的默认值 0；createVoxelDemBackground 已按 DEM 最低高程归零，不改 loader.minElevation。
    Instance bgInstance{};
    bgInstance.meshId = static_cast<uint32_t>(n_modelmesh);
    glm::mat4 bgunit = glm::mat4(1.0f);
    // here for 0-9 will become -5 - 4
    glm::vec3 bgShift = glm::vec3{-floor(modelio->voxelSize_XZY.x / 2.0+0.5), 0 - loader.minElevation,
                                  -floor(modelio->voxelSize_XZY.z / 2.0+0.5)};

//    glm::vec3 bgShift = glm::vec3{0,0,0};

    glm::vec3 bgScale = glm::vec3{1.0, 1.0, 1.0};
    glm::mat4 bgMat = glm::scale(bgunit, bgScale) * glm::translate(bgunit, bgShift);
    bgInstance.object2worldMatrix = bgMat;
    bgInstance.world2objectMatrix = glm::inverse(bgMat);
    instanceio->instances.emplace_back(bgInstance);


    // background instanceLink
    InstanceLink bgInstanceLink{};
    bgInstanceLink.meshId = bgInstance.meshId;
    instanceio->instanceLinks.emplace_back(bgInstanceLink);

    //--------------------------------------------
    // background voxelLink
    //--------------------------------------------
    // 步骤 4：背景体元写入 NanoVDB（仅写尚未占用且水平坐标在 [0, voxelSize_XZY) 内的格）；每格一个 VoxelLink，faceId = 5。
    for (int kvoxel = 0; kvoxel < bgModel.voxelIds.size(); kvoxel++) {
        glm::ivec3 voxelId = glm::ivec3(bgModel.voxelIds[kvoxel]);// + nvmath::vec3i(bgShift);
        // A5-2 兜底：拒绝水平越域背景体元进入 NanoVDB（平面背景 y=-1 合法，仅校验水平 x/z）。
        if (voxelId.x < 0 || voxelId.x >= modelio->voxelSize_XZY.x ||
            voxelId.z < 0 || voxelId.z >= modelio->voxelSize_XZY.z) {
            continue;
        }
        int test = acc.getValue(nanovdb::Coord(voxelId.x, voxelId.y, voxelId.z)); //(1,0,1)

        if (test < 0) {
            acc.setValue(nanovdb::Coord(voxelId.x, voxelId.y, voxelId.z), n_voxel);
            VoxelLink voxellink{};
            glm::ivec3 voxelId_ = glm::ivec3(voxelId.x * 1.0, voxelId.y * 1.0, voxelId.z * 1.0);
            voxellink.voxelId = voxelId_;
            voxellink.instanceId = n_instance;
            voxellink.faceId = 5;
            voxellink.isValid = 1;
            voxellink.aeroId = 0;

            voxelio->voxellinks.emplace_back(voxellink);
            n_voxel++;
        }
    }
    n_instance++;
    n_modelmesh++;


    // 步骤 5：2026-12-15：LAD 栅格（background.isLad / ladfile）改由三维栅格参数统一处理（surface_raster.h：重采样、
    //   nodata 回落，写逐体元 leafDensity，GPU 与原生 CPU 同一路径），这里不再读入（原路径从未接通，读失败会中止）；
    //   着色器的 lads 缓冲只放单个 0 占位（setting.islad 恒为 0）。
    surfio->lads.emplace_back(0);

    /// ------------------------------------
    ///  Divided  Background, Need to be provided
    ///-------------------------------------

    /// ------------------------------------
    ///  Divided  Background, Need to be provided
    ///-------------------------------------

    return true;
}



// 作用：把基元网格由 XYZ（Z 向上，VoxelDesigner 的设计坐标）转为 XZY 轴序（第二轴为高度）。
// 输入：PrimMesh model（顶点位置、体元中心 voxelIds）；mark = 1 时额外保留 isValids / faceIds。
// 输出：新网格；顶点位置与体元坐标交换 y、z；法向、颜色、纹理坐标原样拷贝。
// 副作用：model.indices 被移动（move）走，调用方传入的是按值拷贝的网格。
PrimMesh Scene::XYZ2XZY(PrimMesh model,int mark){
    PrimMesh temp;
    temp.meshId = model.meshId;
    temp.nIndices = model.nIndices;
    temp.nVertices = model.nVertices;
    temp.indices = std::move(model.indices);
    temp.vertices.reserve(model.vertices.size());
    for (const VertexAttribute& source : model.vertices)
    {
        VertexAttribute vertex{};
        vertex.color = source.color;
        // DEFERRED[中] 物理: 位置做了 y/z 交换，但法向 nrm 原样拷贝，未同步交换分量，交换后的网格中法向与面不一致（着色器若使用顶点法向计算余弦/朝向会出错）；另外 y/z 交换是镜像变换，会反转三角形绕序（正反面翻转）；建议：nrm 同样交换为 {x,z,y}，并交换每个三角形的两个索引以保持绕序（ObjMesh 版本同理）。
        vertex.nrm = source.nrm;
        vertex.texCoord = source.texCoord;
        vertex.pos = {source.pos.x, source.pos.z, source.pos.y};
        temp.vertices.emplace_back(vertex);
    }
    temp.nVertices = static_cast<uint32_t>(temp.vertices.size());
    for (int i = 0; i < model.voxelIds.size(); i++)
    {
        glm::vec3 center = {
                model.voxelIds[i].x,
                model.voxelIds[i].z,
                model.voxelIds[i].y};
        temp.voxelIds.emplace_back(center);
    }

    if (mark == 1) {
        temp.isValids.reserve(model.voxelIds.size());
        temp.faceIds.reserve(model.voxelIds.size());
        for (size_t i = 0; i < model.voxelIds.size(); ++i) {
            temp.isValids.emplace_back(i < model.isValids.size() ? model.isValids[i] : int5{});
            temp.faceIds.emplace_back(i < model.faceIds.size() ? model.faceIds[i] : 0);
        }
    }

    return temp;
}


// 作用：与上面的 PrimMesh 版本相同的 y/z 交换，用于 OBJ 网格；只按 nVertices 与实际顶点数的较小者拷贝。
ObjMesh Scene::XYZ2XZY(ObjMesh model){
    ObjMesh temp;
    temp.meshId = model.meshId;
    temp.nIndices = model.nIndices;
    temp.nVertices = model.nVertices;
    temp.indices = model.indices;
    const int vertexCount = static_cast<int>(
        std::min<size_t>(model.nVertices, model.vertices.size()));
    for (int i = 0; i< vertexCount;i++)
    {
        VertexAttribute vertex = {};
        vertex.color = model.vertices[i].color;
        vertex.nrm = model.vertices[i].nrm;
        vertex.texCoord = model.vertices[i].texCoord;
        vertex.pos = {model.vertices[i].pos.x,
                      model.vertices[i].pos.z,
                      model.vertices[i].pos.y};
        temp.vertices.emplace_back(vertex);
    }


    return temp;
}

// 作用：把 ObjMesh 写成最简 Wavefront OBJ（只有 v 与 f，无法向/纹理），用于调试导出（如 dem.obj）。
// 说明：面索引从 0 起，写出时 +1；打开文件失败时不输出也不报错。
void Scene::outputObjMesh(ObjMesh model, std::string &fileName) {
    // DEFERRED[低] 错误处理: 窄字符路径打开（中文 projectDir 失败）且打开失败时静默不输出；ObjMesh 按值传入复制整个 DEM 网格；默认 6 位有效数字输出坐标，大场景（>1e5 m 量级或 UTM 坐标）精度丢失；建议：u8path 打开并报错，const 引用传参，设置 std::setprecision(9)。
    std::ofstream outfile(fileName);

    if (outfile.is_open()){
        for (auto & vertice : model.vertices){
            outfile << "v " << vertice.pos.x << " "
            << vertice.pos.y << " "
            << vertice.pos.z << " " << std::endl;
        }
        for (int k = 0; k < model.indices.size(); k = k+3){
            outfile << "f " << model.indices[k] + 1 << " "
            << model.indices[k + 1] + 1 << " "
            << model.indices[k + 2] + 1 << " " << std::endl;
        }
        outfile.close();
    }

}
