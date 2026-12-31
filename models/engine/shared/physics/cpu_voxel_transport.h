// 原生 CPU 体元辐射传输：共享方向采样、代理几何求交和逐段透射计算。

#pragma once
#include "cpu_voxel_ray.h"
#include "voxel_optics_cpp.h"
#include "../../raytracing/cpu_ray_bvh.h"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace histream::voxel {
using voxelrt::OccupiedVoxelHit;
using voxelrt::IndexRay;
using voxelrt::traceOccupiedVoxel;
using voxelrt::visitVoxelSegments;
// 在进入传输循环前拦截不满足约束的参数。
inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
constexpr int angleCount = 64;
constexpr float twoPi = 6.28318530717958647692f;

// 将已有索引坐标和方向转换为遍历器的射线，不改变长度尺度。
inline IndexRay indexRay(glm::vec3 origin, glm::vec3 direction, double minTime = 0.0)
{
    return {{origin.x, origin.y, origin.z}, {direction.x, direction.y, direction.z}, minTime};
}

// 读取与着色器同序的 64 个漫射方向，保证方向索引可互换。
inline std::array<glm::vec3, angleCount> diffuseDirections()
{
#include "../shader/histream/voxel_directions.h"
    return DIFFUSE_DIRECTIONS;
}

// voxel_dirrot.glsl: the PCG key is the block coordinate, collision order,
// sample set and face. Neither wavelength nor OpenMP scheduling affects it.
inline glm::mat3 diffuseRotation(glm::ivec3 id, int flags, int order, int set, int face)
{
    const auto pcg = [](glm::uvec3 v) {
        v = v * 1664525u + 1013904223u;
        v.x += v.y * v.z;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        v ^= v >> 16u;
        v.x += v.y * v.z;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        return v;
    };
    const std::uint32_t salt = order * 4096u + set * 8u + face;
    const glm::uvec3 block(id >> ((flags >> 8) & 7));
    const auto hash = pcg(pcg(block ^ glm::uvec3(salt * 0x9e3779b9u, salt * 0x85ebca6bu, salt * 0xc2b2ae35u)));
    const auto u = glm::vec3(hash >> 8u) * (1.0f / 16777216.0f);
    const float a = std::sqrt(1.0f - u.x), b = std::sqrt(u.x);
    const float x = a * std::sin(twoPi * u.y), y = a * std::cos(twoPi * u.y);
    const float z = b * std::sin(twoPi * u.z), w = b * std::cos(twoPi * u.z);
    return glm::mat3(1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y),
                     2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x),
                     2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y));
}

// An OBJ proxy contains the exterior of each property mesh, not six faces
// for every occupied cell. In particular a ray from inside a roof can cross
// many neighbouring roof cells without ever meeting a reflecting surface.
// Intersect the same host triangles and placements as the Vulkan TLAS; the
// NanoVDB lookup after each crossing still owns material/state resolution.
template<class SceneIO, class Surface>
struct ProxyTraversal {
    const SceneIO& scene;
    const nanovdb::Int32Grid& grid;
    glm::vec3 half;
    std::vector<std::size_t> instanceIds;
    std::optional<raytracing::TriangleBvh> bvh;

    // 按需从场景网格及实例建立代理求交结构；关闭对象支持时跳过。
    ProxyTraversal(const SceneIO& scene, const nanovdb::Int32Grid& grid, bool objects)
        : scene(scene), grid(grid), half((scene.voxelSize_XZY.x + 1) / 2, 0, (scene.voxelSize_XZY.z + 1) / 2)
    {
        if (!objects) return;
        const auto& meshes = scene.m_meshio->primMeshes;
        const auto& placements = scene.m_instanceio->instances;
        std::vector<std::vector<raytracing::Triangle>> triangles(meshes.size());
        std::vector<raytracing::Instance> instances;
        for (std::size_t id = 0; id < placements.size(); ++id) {
            const auto& placement = placements[id];
            // Rotated/scaled objects have an empty logical placement plus a
            // separate axis-aligned world proxy, just as in the TLAS builder.
            if (placement.meshId < 0) continue;
            const auto& mesh = meshes.at(placement.meshId);
            if (mesh.indices.empty()) continue;
            auto& target = triangles[placement.meshId];
            if (target.empty()) {
                require(mesh.indices.size() % 3 == 0, "invalid proxy triangle list");
                target.resize(mesh.indices.size() / 3);
                for (std::size_t k = 0; k < mesh.indices.size(); ++k) {
                    const auto& p = mesh.vertices.at(mesh.indices[k]).pos;
                    target[k / 3].vertices[k % 3] = {p.x, p.y, p.z};
                }
            }
            raytracing::Instance instance;
            instance.mesh = placement.meshId;
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 4; ++col) {
                    instance.localToWorld.rows[row][col] = placement.object2worldMatrix[col][row];
                    instance.worldToLocal.rows[row][col] = placement.world2objectMatrix[col][row];
                }
            }
            instances.push_back(instance);
            instanceIds.push_back(id);
        }
        require(!instances.empty(), "missing proxy geometry");
        bvh.emplace(std::move(triangles), std::move(instances));
    }

    // The back cell emits/scatters along the segment just traversed. The front
    // cell may terminate the ray on a solid. Keep the two lookups distinct.
    template<class Visit>
    std::optional<OccupiedVoxelHit> walk(glm::vec3 origin, glm::vec3 direction, float minimum, int ignored,
                                         const std::vector<Surface>* media, Visit&& visit) const
    {
        if (!bvh) return traceOccupiedVoxel(grid, indexRay(origin, direction, minimum), ignored);
        auto access = grid.getAccessor();
        const bool outside = media && origin.y > float(grid.indexBBox().max()[1]) + 1.f;
        origin -= half;
        const int maxStep = std::clamp(scene.maxDepth * 128, 128, 2048);
        double queryMin = minimum;
        for (int step = 0; step <= maxStep; ++step) {
            const auto hit = bvh->closestHit({{origin.x, origin.y, origin.z},
                {direction.x, direction.y, direction.z}, queryMin, std::numeric_limits<double>::infinity(), media != nullptr});
            if (!hit) {
                if (media) visit(-1, origin + half, origin + half + direction * 4096.0f);
                return std::nullopt;
            }
            const auto& placement = scene.m_instanceio->instances[instanceIds[hit->instance]];
            const auto& mesh = scene.m_meshio->primMeshes[placement.meshId];
            const auto triangle = hit->triangle * 3;
            const auto& a = mesh.vertices[mesh.indices[triangle]].pos;
            const auto& b = mesh.vertices[mesh.indices[triangle + 1]].pos;
            const auto& c = mesh.vertices[mesh.indices[triangle + 2]].pos;
            const float u = static_cast<float>(hit->u), v = static_cast<float>(hit->v);
            const auto local = a * (1.0f - u - v) + b * u + c * v;
            const auto point = glm::vec3(placement.object2worldMatrix * glm::vec4(local, 1));
            const auto normal = glm::transpose(glm::mat3(placement.world2objectMatrix)) * glm::cross(b - a, c - a);
            const int axis = normal.x != 0.0f ? 0 : normal.y != 0.0f ? 1 : 2;
            require(normal[axis] != 0.0f && normal[(axis + 1) % 3] == 0.0f && normal[(axis + 2) % 3] == 0.0f,
                "expected an axis-aligned solid voxel proxy");
            // getVoxelIdSemi samples the forward cell, not the cell owning the
            // triangle. Exiting into free space does not occlude the ray.
            const auto gridPoint = point + half;
            const auto forward = glm::ivec3(glm::floor(gridPoint + direction * 0.05f));
            const nanovdb::Coord coord(forward.x, forward.y, forward.z);
            const int index = access.getValue(coord);
            if (media) {
                auto previous = gridPoint - direction * 0.05f;
                // At the first crossing of a distant camera ray, the probe may
                // lie on a grid plane to within the resolution of the BVH's
                // float vertex-origin offsets. Classify it in that same frame,
                // without rounding the segment used for the optical integral.
                if (outside && step == 0) {
                    const auto start = origin + half;
                    const auto relative = previous - start;
                    for (int k = 0; k < 3; ++k) {
                        const float boundary = std::round(previous[k]);
                        // Don't collapse the probe itself at astronomical camera distances.
                        if (relative[k] == boundary - start[k] &&
                            std::abs(relative[k]) * std::numeric_limits<float>::epsilon() < 0.05f)
                            previous[k] = boundary;
                    }
                }
                const auto back = glm::ivec3(glm::floor(previous));
                const int source = access.getValue(nanovdb::Coord(back.x, back.y, back.z));
                // The BVH includes both edges of a face. Give a grazing contact
                // between two empty cells half-open ownership (lower edge open).
                // A rejected edge must not reset the optical segment: the ray
                // may still owe the exit half of the previous canopy cell.
                if (source < 0 && index < 0) {
                    const auto lo = glm::min(a, glm::min(b, c));
                    const auto hi = glm::max(a, glm::max(b, c));
                    if ((lo.x < hi.x && local.x == lo.x) || (lo.y < hi.y && local.y == lo.y) ||
                        (lo.z < hi.z && local.z == lo.z)) {
                        queryMin = std::nextafter(hit->distance, std::numeric_limits<double>::infinity());
                        continue;
                    }
                }
                if (source >= 0 && media->at(source).leaf && !visit(source, origin + half, gridPoint)) return std::nullopt;
            }
            if (index >= 0 && index != ignored && (!media || !media->at(index).leaf))
                return OccupiedVoxelHit{index, coord, hit->distance, axis, normal[axis] > 0.0f ? 1 : -1};

            queryMin = minimum;
            origin = point;
            // OffsetRay in centred world coordinates, along the crossed axis.
            const float p = point[axis];
            const int sign = direction[axis] > 0.0f ? 1 : -1;
            origin[axis] = std::abs(p) < 1.0f / 32.0f ? p + sign / 65536.0f
                : glm::intBitsToFloat(glm::floatBitsToInt(p) + (p < 0 ? -sign : sign) * 256);
        }
        throw std::runtime_error("VoxelRT native CPU proxy traversal exceeded the ray step budget");
    }

    // 按给定起始距离和排除项遍历代理几何，获得当前射线的命中结果。
    std::optional<OccupiedVoxelHit> trace(glm::vec3 origin, glm::vec3 direction, float minimum, int ignored = -1) const
    {
        return walk(origin, direction, minimum, ignored, nullptr, [](int, glm::vec3, glm::vec3) { return true; });
    }
};

// Integrate optical depth in grid units. Ray endpoints are measured at proxy
// crossings, not at voxel centres; adjacent cells can have different LAD/G.
template<class Surface>
float transmission(const nanovdb::Int32Grid& grid, const std::vector<Surface>& surfaces, float scale, glm::vec3 start, glm::vec3 end)
{
    const auto delta = end - start;
    const float distance = glm::length(delta);
    if (!(distance > 1.0e-10f)) return 1.0f;
    struct Path {
        const std::vector<Surface>& cells;
        glm::vec3 dir;
        float scale;
        float tau = 0;
    } path{surfaces, delta / distance, scale};
    auto segment = indexRay(start, path.dir);
    segment.maxTime = distance;
    visitVoxelSegments(grid, segment, &path, [](void* context, const OccupiedVoxelHit& hit, double exit) {
        auto& path = *static_cast<Path*>(context);
        const auto& cell = path.cells.at(hit.index);
        if (cell.leaf) path.tau += cell.density * (std::max)(0.0f, optics::CanopyProjection(*cell.leaf, path.dir)) *
                                   path.scale * static_cast<float>(exit - hit.time);
        return true;
    });
    return std::exp(-path.tau);
}

} // namespace histream::voxel
