#include "../../shared/physics/cpu_voxel_ray.h"
#include "../../thirdparty/histream/src/nanoutil/GridBuilder.h"

#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main()
{
    try {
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
        std::cout << "CPU NanoVDB traversal checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
