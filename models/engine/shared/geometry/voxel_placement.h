// 体元基元的实例变换：绕竖直轴旋转、等比缩放，并在必要时重新栅格化几何。

#pragma once

#include "hexvoxel.h"
#include "voxel_boundary.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace voxel_placement {

using voxel_boundary::Cell;
using Point = std::array<double, 3>;

struct Transform {
    double scale;
    double angle;
    double cosine;
    double sine;

    // 校验尺度和角度；对直角倍数用精确的正余弦避免格点漂移。
    Transform(double factor, double degrees)
        : scale(factor), angle(std::remainder(degrees, 360.0))
    {
        if (!(scale > 0.0) || !std::isfinite(scale) || !std::isfinite(angle))
            throw std::invalid_argument("Voxel placement requires a finite, positive scale and a finite angle");
        if (std::remainder(angle, 90.0) == 0.0) {
            const int quadrant = (static_cast<int>(angle / 90.0) + 4) % 4;
            static constexpr double cosines[]{1, 0, -1, 0}, sines[]{0, 1, 0, -1};
            cosine = cosines[quadrant];
            sine = sines[quadrant];
        } else {
            constexpr double radiansPerDegree = 0.017453292519943295;
            cosine = std::cos(angle * radiansPerDegree);
            sine = std::sin(angle * radiansPerDegree);
        }
    }

    // 判断缩放与已归约的旋转是否都保持原样。
    bool identity() const { return scale == 1.0 && angle == 0.0; }
    // 缩放或非直角旋转会改变格点覆盖，须重新投影。
    bool needsReprojection() const { return scale != 1.0 || (cosine != 0.0 && sine != 0.0); }

    // 在 X/Z 平面旋转后等比缩放三轴，平移由外层处理。
    Point apply(Point point) const
    {
        return {scale * (cosine * point[0] - sine * point[2]), scale * point[1],
                scale * (sine * point[0] + cosine * point[2])};
    }
};

// Restore the source origin before rotating. The new origin must also lie on a grid boundary.
inline hexvoxel::HexScene transformTriangles(const hexvoxel::HexScene& source, const Transform& transform)
{
    hexvoxel::HexScene result = source;
    if (result.tris.empty()) return result;
    Point low, high;
    low.fill(std::numeric_limits<double>::infinity());
    high.fill(-std::numeric_limits<double>::infinity());
    for (auto& triangle : result.tris) {
        for (float* vertex : {triangle.p0, triangle.p1, triangle.p2}) {
            const Point world = transform.apply({double(vertex[0]) + source.gridOrigin[0],
                double(vertex[1]) + source.gridOrigin[1], double(vertex[2]) + source.gridOrigin[2]});
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(world[axis]) || std::abs(world[axis]) >= std::numeric_limits<int>::max() / 2.0)
                    throw std::runtime_error("Transformed OBJ exceeds the supported voxel coordinates");
                vertex[axis] = static_cast<float>(world[axis]);
                low[axis] = std::min(low[axis], double(vertex[axis]));
                high[axis] = std::max(high[axis], double(vertex[axis]));
            }
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        const double origin = std::floor(low[axis]);
        result.gridOrigin[axis] = static_cast<float>(origin);
        result.minPos[axis] = static_cast<float>(low[axis] - origin);
        result.maxPos[axis] = static_cast<float>(high[axis] - origin);
    }
    for (auto& triangle : result.tris)
        for (float* vertex : {triangle.p0, triangle.p1, triangle.p2})
            for (int axis = 0; axis < 3; ++axis) vertex[axis] -= result.gridOrigin[axis];
    return result;
}

// Rasterize solid primitive cells to every world cell with positive volume overlap. Half-open
// grid bounds and separating axes prevent mere boundary contact from adding an extra layer.
inline std::vector<Cell> rasterize(const std::vector<Cell>& source, const Transform& transform,
                                   const Cell& origin, const Cell& dimensions)
{
    std::unordered_set<Cell, voxel_boundary::Hash> occupied;
    occupied.reserve(source.size());
    const double projected = std::abs(transform.cosine) + std::abs(transform.sine);
    const double width = 0.5 * transform.scale;
    const double worldHalfWidth = width * projected;
    const double separatingDistance = width + 0.5 * projected;
    for (const Cell& cell : source) {
        Point center = transform.apply({cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5});
        Cell first{}, end{};
        for (int axis = 0; axis < 3; ++axis) {
            const double halfWidth = axis == 1 ? width : worldHalfWidth;
            center[axis] += origin[axis];
            first[axis] = static_cast<int>(std::clamp(std::floor(center[axis] - halfWidth), 0.0, double(dimensions[axis])));
            end[axis] = static_cast<int>(std::clamp(std::ceil(center[axis] + halfWidth), 0.0, double(dimensions[axis])));
        }
        for (int x = first[0]; x < end[0]; ++x) {
            for (int z = first[2]; z < end[2]; ++z) {
                const double dx = x + 0.5 - center[0], dz = z + 0.5 - center[2];
                if (std::abs(dx * transform.cosine + dz * transform.sine) >= separatingDistance - 1e-10 ||
                    std::abs(-dx * transform.sine + dz * transform.cosine) >= separatingDistance - 1e-10) continue;
                for (int y = first[1]; y < end[1]; ++y) occupied.insert({x, y, z});
            }
        }
    }
    std::vector<Cell> cells(occupied.begin(), occupied.end());
    std::sort(cells.begin(), cells.end());
    return cells;
}

}  // namespace voxel_placement
