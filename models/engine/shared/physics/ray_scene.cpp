// ==========================================================================
// 文件：ray_scene.cpp
// 功能：主动传感器共用 CPU 射线场景实现，见 ray_scene.h。
// ==========================================================================

#include "ray_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace histream::rayscene {

// 将位移逐分量加到射线原点或三维向量。
Vector3 add(const Vector3& a, const Vector3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
// 计算三维点之间的有向位移。
Vector3 sub(const Vector3& a, const Vector3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
// 按同一比例缩放方向向量的三个分量。
Vector3 mul(const Vector3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
// 求方向投影或长度平方所用的内积。
double dot(const Vector3& a, const Vector3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
// 用右手叉积求两条边张成的法向。
Vector3 cross(const Vector3& a, const Vector3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
// 将方向单位化；长度为零或非有限时使用竖直向下方向。
Vector3 normalized(const Vector3& a)
{
    const double len = std::sqrt(dot(a, a));
    return len > 0.0 && std::isfinite(len) ? mul(a, 1.0 / len) : Vector3{0.0, -1.0, 0.0};
}

// 校验网格和实例引用，建立场景及地面的求交结构。
Scene::Scene(Input input, const char* errorPrefix)
{
    const std::string prefix = errorPrefix ? errorPrefix : "ray scene";
    if (input.meshes.empty() || input.instances.empty()) throw std::runtime_error(prefix + ": scene has no mesh instances");
    if (input.ground.size() != input.meshes.size()) input.ground.resize(input.meshes.size(), 0);
    m_sizeNorth = std::max(0.01, input.sizeNorth);
    m_sizeEast = std::max(0.01, input.sizeEast);
    m_instances = input.instances;
    // 局部法向与局部包围盒。
    std::vector<std::array<Vector3, 2>> localBounds(input.meshes.size());
    m_localNormals.resize(input.meshes.size());
    for (std::size_t m = 0; m < input.meshes.size(); ++m) {
        auto& normals = m_localNormals[m];
        normals.reserve(input.meshes[m].size());
        Vector3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (const auto& tri : input.meshes[m]) {
            normals.push_back(normalized(cross(sub(tri.vertices[1], tri.vertices[0]), sub(tri.vertices[2], tri.vertices[0]))));
            for (const auto& v : tri.vertices)
                for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], v[k]); hi[k] = std::max(hi[k], v[k]); }
        }
        localBounds[m] = {lo, hi};
    }
    double top = -1e300, bottom = 1e300;
    for (const auto& inst : input.instances) {
        if (inst.mesh >= input.meshes.size()) throw std::runtime_error(prefix + ": instance references a missing mesh");
        const auto& b = localBounds[inst.mesh];
        if (b[0][0] > b[1][0]) continue;
        for (int c = 0; c < 8; ++c) {
            const Vector3 corner{b[(c & 1) ? 1 : 0][0], b[(c & 2) ? 1 : 0][1], b[(c & 4) ? 1 : 0][2]};
            const Vector3 w = inst.localToWorld.point(corner);
            top = std::max(top, w[1]);
            bottom = std::min(bottom, w[1]);
        }
    }
    if (!(top >= bottom)) { top = 1.0; bottom = 0.0; }
    m_top = top;
    m_bottom = bottom;
    // 地面 BVH：只含 ground 网格的实例。
    std::vector<std::vector<Triangle>> groundMeshes;
    std::vector<Instance> groundInstances;
    std::vector<long long> remap(input.meshes.size(), -1);
    for (const auto& inst : input.instances) {
        if (!input.ground[inst.mesh]) continue;
        if (remap[inst.mesh] < 0) {
            remap[inst.mesh] = static_cast<long long>(groundMeshes.size());
            groundMeshes.push_back(input.meshes[inst.mesh]);
        }
        Instance copy = inst;
        copy.mesh = static_cast<std::size_t>(remap[inst.mesh]);
        groundInstances.push_back(copy);
    }
    if (!groundInstances.empty())
        m_groundBvh = std::make_unique<raytracing::TriangleBvh>(std::move(groundMeshes), std::move(groundInstances));
    m_bvh = std::make_unique<raytracing::TriangleBvh>(std::move(input.meshes), std::move(input.instances));
    m_centreGround = groundHeight(0.5 * m_sizeNorth, 0.5 * m_sizeEast, 0.0);
}

// 将命中三角形的局部法向按实例变换转换为世界方向。
Vector3 Scene::normal(const TriangleHit& hit) const
{
    const Instance& inst = m_instances[hit.instance];
    const Vector3& n = m_localNormals[inst.mesh][hit.triangle];
    Vector3 w{};
    for (int j = 0; j < 3; ++j)
        w[j] = inst.worldToLocal.rows[0][j] * n[0] + inst.worldToLocal.rows[1][j] * n[1] + inst.worldToLocal.rows[2][j] * n[2];
    return normalized(w);
}

// 从场景上方沿竖直方向查询地面，地面缺失或未命中时返回备用值。
double Scene::groundHeight(double north, double east, double fallback) const
{
    if (!m_groundBvh) return fallback;
    const Vector3 origin = world(north, east, m_top + 10.0);
    const auto hit = m_groundBvh->closestHit({origin, {0.0, -1.0, 0.0}, 0.0, m_top - m_bottom + 1.0e5});
    return hit ? origin[1] - hit->distance : fallback;
}

}  // namespace histream::rayscene
