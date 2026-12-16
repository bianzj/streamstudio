#include "cpu_ray_bvh.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace histream::raytracing {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

bool finite(const Vector3& vector)
{
    return std::all_of(vector.begin(), vector.end(), [](double value) { return std::isfinite(value); });
}

struct TriangleIntersection {
    double distance;
    double u;
    double v;
};

// Compute all edge functions in the same projected ray coordinates. Shared
// edges get opposite signs on adjacent triangles without a scale-based epsilon.
std::optional<TriangleIntersection> intersectTriangle(const Triangle& triangle, const Ray& ray, double limit)
{
    int major = 0;
    for (int axis = 1; axis < 3; ++axis)
        if (std::abs(ray.direction[axis]) > std::abs(ray.direction[major])) major = axis;
    if (ray.direction[major] == 0.0) return std::nullopt;
    int x = (major + 1) % 3, y = (major + 2) % 3;
    if (ray.direction[major] < 0.0) std::swap(x, y);
    const double shearX = ray.direction[x] / ray.direction[major];
    const double shearY = ray.direction[y] / ray.direction[major];
    Vector3 a{}, b{}, t{};
    for (int k = 0; k < 3; ++k) {
        const auto& vertex = triangle.vertices[k];
        const double depth = ray.relative(vertex[major], major);
        a[k] = ray.relative(vertex[x], x) - shearX * depth;
        b[k] = ray.relative(vertex[y], y) - shearY * depth;
        t[k] = depth / ray.direction[major];
    }
    const double weight0 = a[1] * b[2] - b[1] * a[2];
    const double weight1 = a[2] * b[0] - b[2] * a[0];
    const double weight2 = a[0] * b[1] - b[0] * a[1];
    if ((weight0 < 0 || weight1 < 0 || weight2 < 0) && (weight0 > 0 || weight1 > 0 || weight2 > 0))
        return std::nullopt;
    const double determinant = weight0 + weight1 + weight2;
    if (determinant == 0 || !std::isfinite(determinant)) return std::nullopt;
    const double u = weight1 / determinant, v = weight2 / determinant;
    const double distance = t[0] + u * (t[1] - t[0]) + v * (t[2] - t[0]);
    if (!std::isfinite(distance) || distance < ray.minimum || distance > limit) return std::nullopt;
    return TriangleIntersection{distance, u, v};
}

} // namespace

Vector3 AffineTransform::point(const Vector3& value) const
{
    auto result = vector(value);
    for (int axis = 0; axis < 3; ++axis) result[axis] += rows[axis][3];
    return result;
}

Vector3 AffineTransform::vector(const Vector3& value) const
{
    Vector3 result{};
    for (int axis = 0; axis < 3; ++axis) {
        const auto& row = rows[axis];
        result[axis] = row[0] * value[0] + row[1] * value[1] + row[2] * value[2];
    }
    return result;
}

TriangleBvh::Bounds::Bounds() : lower{infinity, infinity, infinity}, upper{-infinity, -infinity, -infinity} {}

void TriangleBvh::Bounds::include(const Vector3& point)
{
    for (int axis = 0; axis < 3; ++axis) {
        lower[axis] = (std::min)(lower[axis], point[axis]);
        upper[axis] = (std::max)(upper[axis], point[axis]);
    }
}

void TriangleBvh::Bounds::include(const Bounds& other)
{
    include(other.lower);
    include(other.upper);
}

bool TriangleBvh::Bounds::empty() const { return lower[0] > upper[0]; }

std::optional<double> TriangleBvh::Bounds::entry(const Ray& ray, double limit) const
{
    double enter = ray.minimum, exit = limit;
    for (int axis = 0; axis < 3; ++axis) {
        const double low = std::nextafter(lower[axis], -infinity);
        const double high = std::nextafter(upper[axis], infinity);
        if (ray.direction[axis] == 0.0) {
            if (ray.origin[axis] < low || ray.origin[axis] > high) return std::nullopt;
            continue;
        }
        double a = ray.relative(low, axis) / ray.direction[axis];
        double b = ray.relative(high, axis) / ray.direction[axis];
        if (a > b) std::swap(a, b);
        enter = (std::max)(enter, a);
        exit = (std::min)(exit, b);
        if (enter > exit) return std::nullopt;
    }
    return enter;
}

void TriangleBvh::Tree::build(const std::vector<Bounds>& bounds)
{
    for (std::size_t index = 0; index < bounds.size(); ++index)
        if (!bounds[index].empty()) items.push_back(index);
    if (!items.empty()) buildRange(0, items.size(), bounds);
}

std::size_t TriangleBvh::Tree::buildRange(std::size_t begin, std::size_t end, const std::vector<Bounds>& bounds)
{
    const auto center = [&](std::size_t index, int axis) {
        return 0.5 * bounds[index].lower[axis] + 0.5 * bounds[index].upper[axis];
    };
    Bounds contents, centroids;
    for (auto i = begin; i < end; ++i) {
        const auto item = items[i];
        contents.include(bounds[item]);
        centroids.include(Vector3{center(item, 0), center(item, 1), center(item, 2)});
    }
    const std::size_t index = nodes.size();
    nodes.push_back({contents, begin, end - begin, 0});
    if (end - begin <= 4) return index;
    int axis = 0;
    for (int dimension = 1; dimension < 3; ++dimension)
        if (centroids.upper[dimension] - centroids.lower[dimension] > centroids.upper[axis] - centroids.lower[axis]) axis = dimension;
    const std::size_t middle = begin + (end - begin) / 2;
    std::nth_element(items.begin() + begin, items.begin() + middle, items.begin() + end, [&](std::size_t a, std::size_t b) {
        const double left = center(a, axis), right = center(b, axis);
        return left == right ? a < b : left < right;
    });
    buildRange(begin, middle, bounds);
    nodes[index].right = buildRange(middle, end, bounds);
    nodes[index].count = 0;
    return index;
}

template<class Visit>
bool TriangleBvh::Tree::walk(const Ray& ray, const double& limit, const Visit& visit) const
{
    return !nodes.empty() && nodes.front().bounds.entry(ray, limit) && walkNode(0, ray, limit, visit);
}

template<class Visit>
bool TriangleBvh::Tree::walkNode(std::size_t index, const Ray& ray, const double& limit, const Visit& visit) const
{
    const auto& node = nodes[index];
    if (node.count) {
        for (std::size_t i = node.first; i < node.first + node.count; ++i)
            if (visit(items[i])) return true;
        return false;
    }
    const std::size_t left = index + 1, right = node.right;
    const auto leftEntry = nodes[left].bounds.entry(ray, limit);
    const auto rightEntry = nodes[right].bounds.entry(ray, limit);
    if (!leftEntry) return rightEntry && walkNode(right, ray, limit, visit);
    if (!rightEntry) return walkNode(left, ray, limit, visit);
    if (*leftEntry <= *rightEntry)
        return walkNode(left, ray, limit, visit) || (*rightEntry <= limit && walkNode(right, ray, limit, visit));
    return walkNode(right, ray, limit, visit) || (*leftEntry <= limit && walkNode(left, ray, limit, visit));
}

TriangleBvh::TriangleBvh(std::vector<std::vector<Triangle>> meshes, std::vector<Instance> instances)
    : m_meshes(std::move(meshes)), m_instances(std::move(instances)), m_meshTrees(m_meshes.size())
{
    for (std::size_t mesh = 0; mesh < m_meshes.size(); ++mesh) {
        const auto& triangles = m_meshes[mesh];
        std::vector<Bounds> bounds(triangles.size());
        for (std::size_t i = 0; i < triangles.size(); ++i) {
            for (const auto& vertex : triangles[i].vertices) {
                if (!finite(vertex)) throw std::invalid_argument("RayTracing BVH requires finite triangle vertices");
                bounds[i].include(vertex);
            }
        }
        m_meshTrees[mesh].build(bounds);
    }
    std::vector<Bounds> bounds(m_instances.size());
    for (std::size_t i = 0; i < m_instances.size(); ++i) {
        const auto& instance = m_instances[i];
        if (instance.mesh >= m_meshTrees.size()) throw std::invalid_argument("RayTracing BVH instance names an unknown mesh");
        const auto& tree = m_meshTrees[instance.mesh];
        if (tree.nodes.empty()) continue;
        for (const auto& row : instance.worldToLocal.rows)
            for (const double coefficient : row)
                if (!std::isfinite(coefficient)) throw std::invalid_argument("RayTracing BVH requires a finite inverse instance matrix");
        const auto& mesh = tree.nodes.front().bounds;
        for (int corner = 0; corner < 8; ++corner) {
            Vector3 vertex{};
            for (int axis = 0; axis < 3; ++axis)
                vertex[axis] = (corner & (1 << axis)) ? mesh.upper[axis] : mesh.lower[axis];
            const auto world = instance.localToWorld.point(vertex);
            if (!finite(world)) throw std::invalid_argument("RayTracing BVH requires finite instance bounds");
            bounds[i].include(world);
        }
    }
    m_instanceTree.build(bounds);
}

std::optional<TriangleHit> TriangleBvh::trace(const Ray& ray, bool stopAtFirstHit) const
{
    if (!finite(ray.origin) || !finite(ray.direction) || ray.direction == Vector3{} ||
        !(ray.minimum >= 0.0 && ray.maximum >= ray.minimum) || !std::isfinite(ray.minimum)) return std::nullopt;
    double limit = ray.maximum;
    std::optional<TriangleHit> closest;
    m_instanceTree.walk(ray, limit, [&](std::size_t instanceIndex) {
        const auto& instance = m_instances[instanceIndex];
        const Ray local{instance.worldToLocal.point(ray.origin), instance.worldToLocal.vector(ray.direction), ray.minimum, ray.maximum, ray.voxelCoordinates};
        if (!finite(local.origin) || !finite(local.direction)) return false;
        return m_meshTrees[instance.mesh].walk(local, limit, [&](std::size_t triangleIndex) {
            const auto hit = intersectTriangle(m_meshes[instance.mesh][triangleIndex], local, limit);
            if (!hit) return false;
            if (!closest || hit->distance < limit ||
                std::tie(instanceIndex, triangleIndex) < std::tie(closest->instance, closest->triangle)) {
                limit = hit->distance;
                closest = TriangleHit{instanceIndex, triangleIndex, hit->distance, hit->u, hit->v};
            }
            return stopAtFirstHit;
        });
    });
    return closest;
}

std::optional<TriangleHit> TriangleBvh::closestHit(const Ray& ray) const { return trace(ray, false); }
bool TriangleBvh::occluded(const Ray& ray) const { return trace(ray, true).has_value(); }

} // namespace histream::raytracing
