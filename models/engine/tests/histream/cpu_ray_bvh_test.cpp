// CPU ray tracing: compare the acceleration structure with direct triangle intersections.
#include "../../raytracing/cpu_ray_bvh.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

// These vector operations provide an independent reference for BVH queries.
namespace {

using namespace histream::raytracing;

// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Compare intersection coordinates with a strict absolute tolerance of 1e-10.
bool near(double a, double b) { return std::abs(a - b) < 1.0e-10; }

// Form an edge or a displacement from the first triangle vertex.
Vector3 subtract(const Vector3& a, const Vector3& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

// Form the oriented perpendicular used in the barycentric intersection test.
Vector3 cross(const Vector3& a, const Vector3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// Project one vector onto another without normalizing either operand.
double dot(const Vector3& a, const Vector3& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Reject near-parallel rays, points outside the triangle and distances outside the ray interval.
std::optional<double> bruteIntersection(const Triangle& triangle, const Ray& ray)
{
    const auto edge1 = subtract(triangle.vertices[1], triangle.vertices[0]);
    const auto edge2 = subtract(triangle.vertices[2], triangle.vertices[0]);
    const auto p = cross(ray.direction, edge2);
    const double determinant = dot(edge1, p);
    if (std::abs(determinant) < 1.0e-12) return std::nullopt;
    const auto radial = subtract(ray.origin, triangle.vertices[0]);
    const double u = dot(radial, p) / determinant;
    const auto q = cross(radial, edge1);
    const double v = dot(ray.direction, q) / determinant;
    const double distance = dot(edge2, q) / determinant;
    if (u < 0 || v < 0 || u + v > 1 || distance < ray.minimum || distance > ray.maximum) return std::nullopt;
    return distance;
}

} // namespace

// Check instance transforms, then compare repeatable random rays against exhaustive search.
int main()
{
    try {
        const Triangle a{{{{0, 0, 0}, {1, 0, 0}, {0, 0, 1}}}};
        const Triangle b{{{{1, 0, 1}, {0, 0, 1}, {1, 0, 0}}}};
        Instance transformed;
        transformed.localToWorld.rows = {{{0, 0, 2, 10}, {0, 3, 0, 4}, {-1, 0, 0, 5}}};
        transformed.worldToLocal.rows = {{{0, 0, -1, 5}, {0, 1.0 / 3.0, 0, -4.0 / 3.0}, {0.5, 0, 0, -5}}};
        Instance elevated;
        elevated.localToWorld.rows[1][3] = 1;
        elevated.worldToLocal.rows[1][3] = -1;
        const TriangleBvh scene({{a, b}}, {{}, transformed, elevated, elevated});
        const auto transformedHit = scene.closestHit({{10.6, 10, 4.8}, {0, -2, 0}, 0.01, 10});
        require(transformedHit && transformedHit->instance == 1 && transformedHit->triangle == 0 &&
            near(transformedHit->distance, 3) && near(transformedHit->u, 0.2) && near(transformedHit->v, 0.3),
            "affine instance changed world ray parameter, primitive ID or barycentrics");
        const auto edge = scene.closestHit({{0.5, 2, 0.5}, {0, -1, 0}, 0, 2});
        require(edge && edge->instance == 2 && edge->triangle == 0 && near(edge->distance, 1),
            "shared edge or equal-distance instance tie was not deterministic");
        const auto back = scene.closestHit({{0.25, -5, 0.25}, {0, 1, 0}, 0, 5});
        require(back && back->instance == 0 && back->distance == 5, "backface hit at the far clip was discarded");
        require(!scene.occluded({{0.25, -5, 0.25}, {0, 1, 0}, 0, 4.99}) &&
                scene.occluded({{0.25, -5, 0.25}, {0, 1, 0}, 5, 6}), "occlusion ignored a near or far limit");
        require(!scene.closestHit({{0, 1, 0}, {0, 0, 0}, 0, 10}) &&
                !scene.closestHit({{0, 1, 0}, {0, std::numeric_limits<double>::quiet_NaN(), 0}, 0, 10}),
                "nontraceable direction produced a hit");
        require(!TriangleBvh({{}}, {{}}).occluded({{0, 1, 0}, {0, -1, 0}, 0, 10}), "empty geometry produced a hit");

        std::mt19937 random(4321);
        std::uniform_real_distribution<double> value(-3.0, 3.0);
        std::vector<Triangle> triangles(123);
        for (auto& triangle : triangles)
            for (auto& vertex : triangle.vertices)
                for (auto& coordinate : vertex) coordinate = value(random);
        const TriangleBvh randomized({triangles}, {{}});
        for (int rayIndex = 0; rayIndex < 1500; ++rayIndex) {
            const Ray ray{{value(random), value(random), value(random)},
                {value(random), value(random), value(random)}, 0.01, 10.0};
            double nearest = ray.maximum;
            std::optional<std::size_t> expected;
            for (std::size_t i = 0; i < triangles.size(); ++i) {
                const auto distance = bruteIntersection(triangles[i], ray);
                if (distance && *distance < nearest) {
                    nearest = *distance;
                    expected = i;
                }
            }
            const auto hit = randomized.closestHit(ray);
            require(hit.has_value() == expected.has_value() && randomized.occluded(ray) == expected.has_value(), "BVH differs from brute-force hit classification");
            if (hit) require(hit->triangle == *expected && near(hit->distance, nearest), "BVH differs from brute-force nearest hit");
        }
        std::cout << "CPU triangle BVH checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
