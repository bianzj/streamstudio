// Geometry regression: object transforms and voxel placement must use the same coordinate frame.
#include "shared/geometry/voxel_placement.h"

#include <cmath>
#include <iostream>

// Keep assertions and the failure tally local to this standalone check.
namespace {

int failures = 0;

// Accumulate independent failures so one run reports all placement mismatches.
void require(bool condition, const char* message)
{
    if (!condition) {
        ++failures;
        std::cerr << message << '\n';
    }
}

// Scale and rotate a square on a grid with a nonzero origin, then check the reprojected geometry.
void checkReprojection()
{
    using namespace voxel_placement;
    // A 0.6 m square in the YZ plane whose source grid has a nonzero origin.
    hexvoxel::HexScene source;
    source.voxelSize = 1;
    source.gridOrigin[0] = 3;
    source.gridOrigin[1] = 2;
    source.gridOrigin[2] = -2;
    source.tris = {{{.2f, .2f, .3f}, {.2f, .8f, .3f}, {.2f, .8f, .9f}},
                   {{.2f, .2f, .3f}, {.2f, .8f, .9f}, {.2f, .2f, .9f}}};
    source.objects = {{"square", false, 0, 2}};
    const double cosine = std::sqrt(3.0) / 2;
    for (double scale : {0.5, 1.0, 2.0}) {
        const Transform placement(scale, 30);
        const auto placed = transformTriangles(source, placement);
        const auto& point = placed.tris.front().p0;
        require(std::abs(point[0] + placed.gridOrigin[0] - scale * (3.2 * cosine + .85)) < 1e-6 &&
                    std::abs(point[2] + placed.gridOrigin[2] - scale * (1.6 - 1.7 * cosine)) < 1e-6,
                "The triangle rotation must use its absolute source voxel coordinates");
        hexvoxel::HexConfig config;
        config.includeInteriors = false;
        const auto result = hexvoxel::compute(placed, config, nullptr, 0, nullptr);
        double area[3]{}, leafArea = 0;
        bool xCovered = false, zCovered = false;
        for (const auto& voxel : result.voxels) {
            if (voxel.kind != hexvoxel::VoxelKind::MIXED) continue;
            for (int axis = 0; axis < 3; ++axis) area[axis] += voxel.projectedArea[axis];
            leafArea += voxel.hex.rho;
            xCovered = xCovered || voxel.cover[0] > 0;
            zCovered = zCovered || voxel.cover[2] > 0;
        }
        const double expected = .36 * scale * scale;
        require(std::abs(leafArea - expected) < 5e-6, "Scaling must conserve the transformed surface area across cells");
        require(std::abs(area[0] - expected * cosine) < 5e-6 && std::abs(area[1]) < 1e-7 &&
                    std::abs(area[2] - expected * .5) < 5e-6 && xCovered && zCovered,
                "At 30 degrees the analytical X and Z projections must both be present in the rasterized masks");
    }
}

// Check primitive placement separately from the triangle reprojection path.
void checkPrimitivePlacement()
{
    using namespace voxel_placement;
    const std::vector<Cell> solid{{0, 0, 0}, {1, 0, 0}};
    const Cell origin{5, 2, 7}, dimensions{20, 20, 20};
    const auto identity = rasterize(solid, Transform(1, 360), origin, dimensions);
    require(identity == std::vector<Cell>{{5, 2, 7}, {6, 2, 7}},
            "Full turns keep the identity placement and rasterization does not expand boundary-only overlaps");
    const auto quarterTurn = rasterize(solid, Transform(2, 90), origin, dimensions);
    std::vector<Cell> exact;
    for (int x : {3, 4}) for (int y : {2, 3}) for (int z : {7, 8, 9, 10}) exact.push_back({x, y, z});
    require(quarterTurn == exact, "A scaled 90-degree primitive must rotate around the fixed placement origin");
    int wall = 0, roof = 0;
    voxel_boundary::emit(quarterTurn, [&](const voxel_boundary::Quad& quad, const Cell& normal) {
        if (normal[1] == 0) ++wall;
        if (normal[1] == 1) {
            ++roof;
            for (const auto& point : quad) require(point[1] == 4, "Roof geometry must coincide with the occupied world grid top");
        }
    });
    require(wall == 24 && roof == 8, "World-aligned meshes may expose only the actual outer walls and roof cells");
    const auto angled = rasterize({{0, 0, 0}}, Transform(1, 30), origin, dimensions);
    require(angled == std::vector<Cell>{{4, 2, 7}, {4, 2, 8}, {5, 2, 7}, {5, 2, 8}},
            "The oblique primitive must cover exactly the cells with nonzero area overlap");
    require(rasterize({{0, 0, 0}}, Transform(.25, 90), {0, 0, 0}, dimensions).empty(),
            "An object entirely beyond the domain may touch its grid boundary without occupying a cell");
    require(rasterize({{0, 0, 0}}, Transform(.25, 90), {1, 0, 0}, dimensions) == std::vector<Cell>{{0, 0, 0}},
            "A sub-cell object with positive overlap must still occupy its boundary cell");
}

}  // namespace

// Run both placement paths and translate the accumulated failures into an exit status.
int main()
{
    checkReprojection();
    checkPrimitivePlacement();
    if (!failures) std::cout << "Voxel placement: reprojected masks, scaled area, primitive occupancy and proxy geometry passed\n";
    return failures ? 1 : 0;
}
