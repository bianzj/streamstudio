#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Supply only the scene fields the extracted kernels read. Geometry and the
// precomputed reflectance texture factors are fixed inputs in this test.
namespace facetvk {
struct Direction { float x, y, z; };
struct Vertex { std::array<float, 3> normal; };
struct SurfaceOptics {
    float reflectance{}, transmittance{}, emission{}, directIrradiance{};
};
constexpr uint32_t kInactiveSide = 0xffffffffu;
struct GroundBoundary { std::vector<uint32_t> sides; std::vector<float> weights; };
struct GraphDiagnostics { uint32_t surfaceCount{}; };
struct SolveResult {
    std::vector<float> radiosity;
    uint32_t iterations{};
    float maxDelta{};
    std::vector<float> incident;
    float groundRadiosity{};
};
}

struct Edge { uint32_t neighbor, count; };
using Progress = std::function<void(int, const std::string&)>;
using Vec3 = std::array<float, 3>;
struct SurfaceParameters {
    std::vector<float> reflectance{.10f}, transmittance{.05f};
    float tirReflectance{.03f}, tirTransmittance{};
    float sunlitTemperature{300.0f}, shadedTemperature{296.0f};
    std::vector<float> energyReflectance, energyTransmittance;
};
struct Scene {
    uint32_t leafFacetCount{};
    float sunZenith{}, sunAzimuth{}, backgroundAngularStrength{};
    std::vector<facetvk::Vertex> vertices;
    std::vector<SurfaceParameters> materials;
    std::vector<uint32_t> materialIndices;
    std::vector<float> reflectanceTextureFactors;
    size_t facetCount() const { return vertices.size() / 3; }
};

template <typename Fn>
void parallelRanges(size_t count, size_t, Fn&& fn) { fn(0, count); }

float inputWidth;
float xmlFloat(const char*, const char*, float) { return inputWidth; }

#include "facet_window_kernels.inc"

template <typename T = float>
std::vector<T> readVector()
{
    size_t count;
    std::cin >> count;
    std::vector<T> result(count);
    for (T& v : result) std::cin >> v;
    return result;
}

CpuGraph readGraph()
{
    CpuGraph graph;
    graph.denominators = readVector<uint32_t>();
    graph.skyCounts = readVector<uint32_t>();
    graph.groundCounts = readVector<uint32_t>();
    graph.rowOffsets = readVector<uint32_t>();
    const auto neighbor = readVector<uint32_t>();
    const auto count = readVector<uint32_t>();
    for (size_t i = 0; i < neighbor.size(); ++i)
        graph.edges.push_back({neighbor[i], count[i]});
    graph.ground.sides = readVector<uint32_t>();
    graph.ground.weights = readVector();
    graph.diagnostics.surfaceCount = static_cast<uint32_t>(graph.denominators.size());
    return graph;
}

int main(int argc, char** argv)
{
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "longwave") {
        const CpuGraph graph = readGraph();
        float sky;
        uint32_t iterations;
        std::cin >> sky >> iterations;
        const auto reflectance = readVector();
        const auto transmittance = readVector();
        const std::array<std::vector<float>, 2> temperature{readVector(), readVector()};
        const auto fraction = readVector();
        Scene scene;
        const size_t facets = graph.diagnostics.surfaceCount / 2;
        scene.vertices.resize(facets * 3);
        scene.materials.resize(facets);
        for (uint32_t i = 0; i < facets; ++i) {
            scene.materialIndices.push_back(i);
            scene.materials[i].tirReflectance = reflectance[i];
            scene.materials[i].tirTransmittance = transmittance[i];
        }
        if (!std::cin) return 1;
        const auto optics = makeEnergyLongwaveOptics(scene, temperature, fraction);
        const auto solution = solveCpu(graph, optics, [](int, const std::string&) {}, sky, iterations);
        const auto incident = incidentIrradianceCpu(graph, solution, optics, sky);
        for (size_t i = 0; i < solution.radiosity.size(); ++i)
            std::cout << solution.radiosity[i] << ' ' << incident[i] << ' '
                      << optics[i].emission << '\n';
        return 0;
    }
    float totalShortwave, cosineSolarZenith;
    std::cin >> inputWidth >> totalShortwave >> cosineSolarZenith;
    const ShortwaveSpectrum shortwaveSpectrum{readVector(), readVector()};
    Scene scene;
    size_t count;
    std::cin >> count >> scene.leafFacetCount >> scene.backgroundAngularStrength;
    scene.materials.resize(count);
    for (auto& material : scene.materials) {
        material.reflectance = readVector();
        material.transmittance = readVector();
        material.energyReflectance = readVector();
        material.energyTransmittance = readVector();
    }
    std::cin >> count;
    std::vector<float> sunlit(count * 2);
    for (size_t i = 0; i < count; ++i) {
        uint32_t material;
        float texture, cosine;
        std::cin >> material >> texture >> cosine >> sunlit[2 * i] >> sunlit[2 * i + 1];
        scene.materialIndices.push_back(material);
        scene.reflectanceTextureFactors.push_back(texture);
        const facetvk::Vertex vertex{{std::sqrt(1.0f - cosine * cosine), cosine, 0.0f}};
        scene.vertices.insert(scene.vertices.end(), 3, vertex);
    }
    const CpuGraph graph = mode == "shortwave" ? readGraph() : CpuGraph{};
    if (!std::cin) return 1;
    replayWindows("", shortwaveSpectrum, scene, sunlit, totalShortwave, cosineSolarZenith, graph);
}
