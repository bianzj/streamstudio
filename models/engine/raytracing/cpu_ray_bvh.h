// CPU 射线求交接口：约定射线参数范围、局部网格与实例变换，并区分最近命中和遮挡查询。

#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace histream::raytracing {

using Vector3 = std::array<double, 3>;

struct Ray {
    Vector3 origin;
    Vector3 direction;
    double minimum = 0.0;
    double maximum = std::numeric_limits<double>::infinity();
    // Voxel proxies use Vulkan's float relative coordinates, notably at shared
    // edges. Other users retain the original double-precision intersection.
    bool voxelCoordinates = false;
    // 仅体素代理将相对坐标舍入到 float，以对齐 Vulkan 在共享边界处的判定。
    double relative(double coordinate, int axis) const {
        const double delta = coordinate - origin[axis];
        return voxelCoordinates ? static_cast<double>(static_cast<float>(delta)) : delta;
    }
};

struct Triangle {
    std::array<Vector3, 3> vertices;
};

struct AffineTransform {
    std::array<std::array<double, 4>, 3> rows{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};

    Vector3 point(const Vector3& value) const;
    Vector3 vector(const Vector3& value) const;
};

struct Instance {
    std::size_t mesh = 0;
    AffineTransform localToWorld;
    AffineTransform worldToLocal;
};

struct TriangleHit {
    std::size_t instance;
    std::size_t triangle;
    double distance;
    double u;
    double v;
};

// Immutable two-level BVH. IDs index the input geometry. The distance is the
// parameter of the input ray, including through non-uniform instance transforms.
class TriangleBvh {
public:
    TriangleBvh(std::vector<std::vector<Triangle>> meshes, std::vector<Instance> instances);
    std::optional<TriangleHit> closestHit(const Ray& ray) const;
    bool occluded(const Ray& ray) const;

private:
    struct Bounds {
        Vector3 lower;
        Vector3 upper;
        Bounds();
        void include(const Vector3& point);
        void include(const Bounds& other);
        bool empty() const;
        std::optional<double> entry(const Ray& ray, double limit) const;
    };

    struct Node {
        Bounds bounds;
        std::size_t first{};
        std::size_t count{};
        std::size_t right{};
    };

    struct Tree {
        std::vector<std::size_t> items;
        std::vector<Node> nodes;
        void build(const std::vector<Bounds>& bounds);
        std::size_t buildRange(std::size_t begin, std::size_t end, const std::vector<Bounds>& bounds);
        template<class Visit> bool walk(const Ray& ray, const double& limit, const Visit& visit) const;
        template<class Visit> bool walkNode(std::size_t index, const Ray& ray, const double& limit, const Visit& visit) const;
    };

    std::optional<TriangleHit> trace(const Ray& ray, bool stopAtFirstHit) const;

    std::vector<std::vector<Triangle>> m_meshes;
    std::vector<Instance> m_instances;
    std::vector<Tree> m_meshTrees;
    Tree m_instanceTree;
};

} // namespace histream::raytracing
