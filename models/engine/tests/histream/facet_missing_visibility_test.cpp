// FacetRT regression for filling unsampled visibility rows while retaining inactive sides.
#include "facetrt_vulkan.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

// Build a small deterministic mesh and check its visibility buffers locally.
namespace {
// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Append three vertices with upward normals in the layout consumed by the visibility routine.
void triangle(std::vector<facetvk::Vertex>& vertices, const std::array<float, 3>& a,
              const std::array<float, 3>& b, const std::array<float, 3>& c)
{
    for (const auto& point : {a, b, c}) {
        facetvk::Vertex vertex{};
        for (size_t i = 0; i < 3; ++i) vertex.position[i] = point[i];
        vertex.normal[1] = 1.0f;
        vertices.push_back(vertex);
    }
}
}

// Seed partially populated sky, ground and CSR rows and check the repaired visibility data.
int main(int argc, char** argv)
{
    try {
        std::vector<facetvk::Vertex> vertices;
        triangle(vertices, {-0.001f, 0, 0}, {0.001f, 0, 0}, {0, 0, 0.002f});
        triangle(vertices, {0, 1, -50}, {50, 1, -50}, {50, 1, 50});
        triangle(vertices, {0, 1, -50}, {50, 1, 50}, {0, 1, 50});
        triangle(vertices, {-50, -2, -50}, {50, -2, -50}, {0, -2, 50});

        std::vector<uint32_t> denom{0, 0, 8, 8, 8, 8, 8, 0};
        std::vector<uint32_t> sky{0, 0, 8, 5, 8, 5, 8, 0};
        std::vector<uint32_t> ground{0, 0, 0, 0, 0, 0, 0, facetvk::kInactiveSide};
        std::vector<uint32_t> rows{0, 0, 0, 0, 1, 1, 2, 2, 2};
        std::vector<facetvk::CsrEdge> edges{{5, 3}, {3, 3}};
        require(facetvk::completeMissingVisibility(vertices, {}, denom, sky, ground, rows, edges) == 2,
                "both active undersampled sides should receive a row");
        const float upperSky = float(sky[0]) / denom[0];
        require(upperSky > 0.35f && upperSky < 0.65f && ground[0] == 0,
                "partially shaded receiving facet was treated as open sky");
        require(sky[1] == 0 && rows[2] > rows[1], "undersampled underside should see the ground facet");
        for (uint32_t side = 0; side < denom.size(); ++side) {
            if (ground[side] == facetvk::kInactiveSide) {
                require(denom[side] == 0 && rows[side] == rows[side + 1], "added a receiving row for inactive soil side");
                continue;
            }
            uint32_t total = sky[side] + ground[side];
            for (uint32_t k = rows[side]; k < rows[side + 1]; ++k) {
                total += edges[k].count;
                require(ground[edges[k].neighbor] != facetvk::kInactiveSide, "ray used an inactive soil side");
            }
            require(total == denom[side], "filled visibility row loses or adds irradiance at uniform radiance");
        }
        require(denom[3] == 8 && sky[3] == 5 && rows[4] - rows[3] == 1 &&
                edges[rows[3]].neighbor == 5 && edges[rows[3]].count == 3,
                "supplemental tracing changed a sampled row");
        std::cout << "partly blocked upper-side sky fraction " << upperSky << ", all active rows closed\n";

        // 分母为 0 的侧已有边（周期边界下由别的侧的无向采样带来，求解时不读取）：
        // 不能中止运行；补采样后整行替换，旧边不得残留，其它行不变。
        {
            std::vector<uint32_t> d{0, 0, 8, 8, 8, 8, 8, 0};
            std::vector<uint32_t> s{0, 0, 8, 5, 8, 5, 8, 0};
            std::vector<uint32_t> g{0, 0, 0, 0, 0, 0, 0, facetvk::kInactiveSide};
            std::vector<uint32_t> r{0, 1, 1, 1, 2, 2, 3, 3, 3};
            std::vector<facetvk::CsrEdge> e{{3, 2}, {5, 3}, {3, 3}};
            require(facetvk::completeMissingVisibility(vertices, {}, d, s, g, r, e) == 2,
                    "an unsampled side with stale edges was not resampled");
            for (uint32_t side = 0; side < d.size(); ++side) {
                if (g[side] == facetvk::kInactiveSide) continue;
                uint32_t total = s[side] + g[side];
                for (uint32_t k = r[side]; k < r[side + 1]; ++k) total += e[k].count;
                require(total == d[side], "stale edges survived in a replaced row");
            }
            require(r.back() == e.size() && r[4] - r[3] == 1 && e[r[3]].neighbor == 5 && e[r[3]].count == 3 &&
                    r[6] - r[5] == 1 && e[r[5]].neighbor == 3 && e[r[5]].count == 3,
                    "replacing a stale row changed a measured row");
        }
        // 缺采样侧是退化面元、补采样没有结果：不中止，原有行原样保留。
        {
            auto flat = vertices;
            for (size_t i = 0; i < 3; ++i) {
                flat[i].position[0] = float(i);
                flat[i].position[1] = flat[i].position[2] = 0.0f;
            }
            std::vector<uint32_t> d{0, 0, 8, 8, 8, 8, 8, 0};
            std::vector<uint32_t> s{0, 0, 8, 5, 8, 5, 8, 0};
            std::vector<uint32_t> g{0, 0, 0, 0, 0, 0, 0, facetvk::kInactiveSide};
            const std::vector<uint32_t> r0{0, 1, 1, 1, 2, 2, 3, 3, 3};
            auto r = r0;
            std::vector<facetvk::CsrEdge> e{{3, 2}, {5, 3}, {3, 3}};
            require(facetvk::completeMissingVisibility(flat, {}, d, s, g, r, e) == 0,
                    "a degenerate facet was reported as resampled");
            require(r == r0 && e.size() == 3 && e[0].neighbor == 3 && e[0].count == 2 && d[0] == 0,
                    "an unresampled row was modified");
        }
        std::cout << "unsampled sides with existing edges are replaced or kept, never fatal\n";
        // 边表容量不足（2026-12-09，森林全量补算超过 GPU 单缓冲）：减少每侧射线数或截断，补算后的边数
        // 不超过容量，补算行仍闭合、分母等于实际射线数，其余缺采样侧保持无样本，已测量行不变。
        for (const uint64_t room : {0ULL, 1ULL, 2ULL, 3ULL, 1000ULL}) {
            std::vector<uint32_t> d{0, 0, 8, 8, 8, 8, 8, 0};
            std::vector<uint32_t> s{0, 0, 8, 5, 8, 5, 8, 0};
            std::vector<uint32_t> g{0, 0, 0, 0, 0, 0, 0, facetvk::kInactiveSide};
            std::vector<uint32_t> r{0, 0, 0, 0, 1, 1, 2, 2, 2};
            std::vector<facetvk::CsrEdge> e{{5, 3}, {3, 3}};
            const uint64_t capacity = e.size() + room;
            facetvk::ResampleStats stats;
            const uint32_t resampled = facetvk::completeMissingVisibility(vertices, {}, d, s, g, r, e, capacity, &stats);
            require(stats.raysPerSide == 24 || stats.raysPerSide == 48 || stats.raysPerSide == 72,
                    "resampling used an unexpected ray count");
            require(resampled + stats.capacitySkippedSides == 2, "capacity-limited sides were lost");
            require(e.size() <= capacity && r.back() == e.size(), "supplemented graph exceeds the edge capacity");
            require(room < 1000ULL || (stats.raysPerSide == 72 && resampled == 2 && d[0] == denom[0] &&
                                        s[0] == sky[0] && r == rows && e.size() == edges.size()),
                    "ample capacity changed the unlimited result");
            for (uint32_t side = 0; side < 2; ++side) {
                uint32_t total = s[side] + g[side];
                for (uint32_t k = r[side]; k < r[side + 1]; ++k) total += e[k].count;
                require(d[side] == 0 ? total == 0 && r[side] == r[side + 1] : d[side] == stats.raysPerSide && total == d[side],
                        "capacity-limited row is not closed or kept unsampled");
            }
            require(d[3] == 8 && s[3] == 5 && r[4] - r[3] == 1 && e[r[3]].neighbor == 5 && e[r[3]].count == 3,
                    "capacity-limited resampling changed a sampled row");
            std::cout << "edge room " << room << ": " << stats.raysPerSide << " rays, " << resampled << " resampled, "
                      << stats.capacitySkippedSides << " kept unsampled\n";
        }
        if (argc > 1) {
            facetvk::Config config;
            config.rasterWidth = config.rasterHeight = 32;
            config.visibilityBackend = facetvk::VisibilityBackend::Raster;
            facetvk::FacetrtVulkan model;
            model.initialize(config, argv[1]);
            model.setGeometry(vertices);
            model.setGroundFacets(3U);
            const auto graph = model.buildVisibilityGraph({{0.0f, 1.0f, 0.0f}});
            require(graph.zeroSampleSides >= 2 && graph.resampledSides == graph.zeroSampleSides,
                    "Vulkan graph did not recover the undersampled sides");
            require(graph.maxClosureError < 1.0e-6f, "supplemented Vulkan graph is not closed");
            std::vector<facetvk::SurfaceOptics> optics(denom.size());
            optics[0].reflectance = 0.5f;
            optics[6].emission = 30.0f;
            const auto solution = model.solve(optics, 100.0f, 8U);
            require(model.supportsGpuIncident() && solution.incident.size() == denom.size(),
                    "GPU incident shader was unavailable");
            require(std::abs(solution.incident[0] - 100.0f * upperSky) < 1.0e-4f,
                    "GPU receiver did not use the traced sky and occluder weights");
            require(std::abs(solution.radiosity[0] - 0.5f * solution.incident[0]) < 1.0e-4f,
                    "GPU radiosity and incident shaders disagree on the recovered row");
            auto host = solution;
            host.incident.clear();
            const auto incident = model.incidentIrradiance(host, optics, 100.0f);
            for (size_t side = 0; side < incident.size(); ++side)
                require(std::abs(incident[side] - solution.incident[side]) < 1.0e-4f,
                        "GPU and host incident evaluation disagree");
            require(incident[7] == 0.0f, "inactive soil side received diffuse irradiance");
            std::cout << "GPU and host agree, recovered receiver irradiance " << incident[0] << " W/m2\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
