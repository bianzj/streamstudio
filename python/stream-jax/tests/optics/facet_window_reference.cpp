// 面元谱窗和长波传输的独立参照，复用测试提取的原生内核。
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
// 保持原生向量的三个单精度分量。
struct Direction { float x, y, z; };
// 固定几何下只需向内核提供顶点法线。
struct Vertex { std::array<float, 3> normal; };
// 单个表面侧的光学系数和当前源项。
struct SurfaceOptics {
    float reflectance{}, transmittance{}, emission{}, directIrradiance{};
};
constexpr uint32_t kInactiveSide = 0xffffffffu;
// 地面边界通过面元侧编号及对应权重参与交换。
struct GroundBoundary { std::vector<uint32_t> sides; std::vector<float> weights; };
// 记录展开侧别后的图节点数。
struct GraphDiagnostics { uint32_t surfaceCount{}; };
// 传递辐射度、入射量、地面项及收敛诊断。
struct SolveResult {
    std::vector<float> radiosity;
    uint32_t iterations{};
    float maxDelta{};
    std::vector<float> incident;
    float groundRadiosity{};
};
}

// 有向边以邻接节点和命中计数表示。
struct Edge { uint32_t neighbor, count; };
using Progress = std::function<void(int, const std::string&)>;
using Vec3 = std::array<float, 3>;
// 区分原始反透射谱、能量谱窗、热红外属性和双状态温度。
struct SurfaceParameters {
    std::vector<float> reflectance{.10f}, transmittance{.05f};
    float tirReflectance{.03f}, tirTransmittance{};
    float sunlitTemperature{300.0f}, shadedTemperature{296.0f};
    std::vector<float> energyReflectance, energyTransmittance;
};
// 为提取内核提供最小场景接口，材料按面元索引访问。
struct Scene {
    uint32_t leafFacetCount{};
    float sunZenith{}, sunAzimuth{}, backgroundAngularStrength{};
    std::vector<facetvk::Vertex> vertices;
    std::vector<SurfaceParameters> materials;
    std::vector<uint32_t> materialIndices;
    std::vector<float> reflectanceTextureFactors;
    // 每三个连续顶点构成一个三角形。
    size_t facetCount() const { return vertices.size() / 3; }
};

// 测试中一次串行处理完整区间，不引入线程调度差异。
template <typename Fn>
void parallelRanges(size_t count, size_t, Fn&& fn) { fn(0, count); }

float inputWidth;
// 以测试输入的窗口宽度代替工程 XML 查询。
float xmlFloat(const char*, const char*, float) { return inputWidth; }

#include "facet_window_kernels.inc"

// 读取以元素个数为前缀的向量，索引由调用方指定整数类型。
template <typename T = float>
std::vector<T> readVector()
{
    size_t count;
    std::cin >> count;
    std::vector<T> result(count);
    for (T& v : result) std::cin >> v;
    return result;
}

// 按输入协议重建 CSR 边、各侧的射线统计和地面权重。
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

// 根据指定模式准备长波图求解或谱窗参照输出。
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
