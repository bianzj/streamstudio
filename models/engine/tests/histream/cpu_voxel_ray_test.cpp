// Test NanoVDB voxel traversal and canopy optics using small synthetic grids.
#include "../../shared/physics/cpu_voxel_ray.h"
#include "../../shared/physics/voxel_optics_cpp.h"
#include "../../shared/geometry/voxellimits.h"
#include "../../thirdparty/histream/src/nanoutil/GridBuilder.h"

#include <iostream>
#include <stdexcept>

// Local assertion support keeps the check independent of the rendering application.
namespace {

// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

// Exercise occupied-cell traversal, clipping, path integrals and coincident sun/view directions.
int main()
{
    try {
        // The GPU grid helper is device-independent: verify exact X capacity,
        // the first multi-row dispatch and rejection beyond X*Z capacity.
        constexpr uint64_t row = 65535ull * 64;
        const auto full = voxellimits::linearGrid(row, 64, 65535, 2);
        const auto split = voxellimits::linearGrid(row + 1, 64, 65535, 2);
        require(full.x == 65535 && full.z == 1 && split.x == 32768 && split.z == 2,
                "linear dispatch lost or duplicated a row");
        // Run an invalid-input case and report whether the expected rejection occurred.
        const auto rejects = [](auto fn) {
            try { fn(); } catch (const std::runtime_error&) { return true; }
            return false;
        };
        require(rejects([&] { voxellimits::linearGrid(2*row+1, 64, 65535, 2); }) &&
                rejects([] { voxellimits::linearGrid(UINT32_MAX + 1ull, 64, 65535, 65535); }) &&
                rejects([] { voxellimits::requireIndex32("test", "table", 1ull << 63, 2); }),
                "unsafe dispatch or wrapped table size accepted");
        constexpr int farCell = 20000000;
        nanovdb::GridBuilder<int32_t> builder(-1);
        auto cells = builder.getAccessor();
        cells.setValue(nanovdb::Coord(1, 0, 0), 7);
        cells.setValue(nanovdb::Coord(farCell, 0, 0), 9);
        cells.setValue(nanovdb::Coord(-5000, 0, 1), 4);
        cells.setValue(nanovdb::Coord(4, 4, 0), 11);
        const auto handle = builder.getHandle<>();
        const auto& grid = *handle.grid<int32_t>();
        using histream::voxelrt::IndexRay;
        using histream::voxelrt::traceOccupiedVoxel;
        using histream::voxelrt::visitVoxelSegments;

        const IndexRay forward{{-2, 0.5, 0.5}, {1, 0, 0}};
        auto hit = traceOccupiedVoxel(grid, forward);
        require(hit && hit->index == 7 && hit->time == 3 && hit->axis == 0 && hit->normalSign == -1, "wrong front hit");
        hit = traceOccupiedVoxel(grid, forward, 7);
        require(hit && hit->index == 9 && hit->time == farCell + 2, "empty space traversal missed far voxel while ignoring source");
        hit = traceOccupiedVoxel(grid, {{3, 0.5, 0.5}, {-1, 0, 0}});
        require(hit && hit->index == 7 && hit->time == 1 && hit->normalSign == 1, "wrong reverse hit");
        hit = traceOccupiedVoxel(grid, {{0, 0.5, 1}, {-1, 0, 0}});
        require(hit && hit->index == 4 && hit->time == 4999, "negative tile or axis-parallel boundary was missed");
        hit = traceOccupiedVoxel(grid, {{3, 3, 0.5}, {1, 1, 0}});
        require(hit && hit->index == 11 && hit->time == 1, "corner crossing skipped the entered cell");

        require(!traceOccupiedVoxel(grid, {{-2, 0.5, 0.5}, {1, 0, 0}, 0, 3}), "ray endpoint reported as a hit");
        require(!traceOccupiedVoxel(grid, {{-2, 0.5, 2}, {1, 0, 0}}), "outer half-open boundary reported as a hit");
        require(!traceOccupiedVoxel(grid, {{1, 0.5, 0.5}, {0, 0, 0}}), "zero direction reported as a hit");
        hit = traceOccupiedVoxel(grid, {{1.25, 0.5, 0.5}, {1, 0, 0}});
        require(hit && hit->index == 7 && hit->time == 0 && hit->axis == -1, "ray starting inside a cell was missed");

        nanovdb::GridBuilder<int32_t> cornerBuilder(-1);
        auto corners = cornerBuilder.getAccessor();
        corners.setValue(nanovdb::Coord(-4, -12, -7), 1);
        corners.setValue(nanovdb::Coord(5, -14, 15), 2);
        const auto cornerHandle = cornerBuilder.getHandle<>();
        const IndexRay reverseDiagonal{{28, 15, -7}, {-2.5, -2.5, 0}};
        require(!traceOccupiedVoxel(*cornerHandle.grid<int32_t>(), reverseDiagonal), "reverse diagonal incorrectly hit a cell");
        // Optical-depth integration needs both a clipped first segment and a
        // clipped final segment. Cells touched only at corners contribute zero.
        nanovdb::GridBuilder<int32_t> canopy(-1);
        auto leaves = canopy.getAccessor();
        leaves.setValue(nanovdb::Coord(-1, 0, 0), 0);
        leaves.setValue(nanovdb::Coord(0, 0, 0), 1);
        leaves.setValue(nanovdb::Coord(2, 0, 0), 2);
        const auto canopyHandle = canopy.getHandle<>();
        const auto& leafGrid = *canopyHandle.grid<int32_t>();
        // Accumulate segment counts and distances; stop models early termination at an opaque cell.
        struct Integral { int count = 0, stop = 3; double length = 0, depth = 0; };
        // Integrate a cell-dependent optical depth and request a stop at the selected crossing.
        const auto integrate = [](void* data, const histream::voxelrt::OccupiedVoxelHit& segment, double end) {
            auto& sum = *static_cast<Integral*>(data);
            require(end > segment.time, "zero-length canopy crossing");
            sum.length += end - segment.time;
            sum.depth += (end - segment.time) * (1 + segment.index);
            return ++sum.count < sum.stop;
        };
        Integral crossing, reverse, opaque{0, 2};
        const IndexRay through{{-0.25, 0.5, 0.5}, {1, 0, 0}, 0, 2.75};
        visitVoxelSegments(leafGrid, through, &crossing, integrate);
        visitVoxelSegments(leafGrid, {{2.5, 0.5, 0.5}, {-1, 0, 0}, 0, 2.75}, &reverse, integrate);
        visitVoxelSegments(leafGrid, through, &opaque, integrate);
        require(crossing.count == 3 && crossing.length == 1.75 && crossing.depth == 3.75, "canopy path integral");
        require(reverse.count == 3 && reverse.depth == crossing.depth, "reverse optical depth");
        require(opaque.count == 2 && opaque.depth == 2.25, "opaque stop ignored");
        // Minimal leaf model for comparing spherical and prescribed inclination distributions.
        struct Leaf { float G = 0.5f; int lidfValid = 0; float lidf[13]{}; } leaf;
        const glm::vec3 up(0, 1, 0);
        const auto phase = histream::optics::CanopyPhase(leaf, up, -up);
        require(std::abs(phase.x - 1.0f/3.0f) < 1e-6f && std::abs(phase.x + phase.y) < 1e-6f,
                "spherical backscatter must select reflection, not transmission");
        require(lidf::sailLeafAngleFrequencies(-0.35, -0.15, leaf.lidf), "invalid SAIL frequencies");
        leaf.lidfValid = 1;
        const float g = histream::optics::CanopyProjection(leaf, up);
        const float gap = histream::optics::Hotspot_Kuusk(up, up, 2, 2, 1.5f, 0.08f, g, g);
        require(g > 0 && g < 1 && std::abs(gap - std::exp(-3.0f * g)) < 1e-6f,
                "coincident sun and sensor must share one optical path");
        std::cout << "CPU NanoVDB traversal and leaf optics checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
