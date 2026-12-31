// CPU 体元射线遍历：在 NanoVDB 索引空间裁剪射线，按需查询首次命中或逐段访问。

#include "cpu_voxel_ray.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace histream::voxelrt {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

// 恰在边界上且沿负方向前进时，将起点归入即将进入的单元。
double enteredCell(double point, double direction)
{
    if (direction < 0 && std::floor(point) == point) point = std::nextafter(point, -infinity);
    return std::floor(point);
}

// 向下对齐到块起始坐标，负坐标同样按数学意义向下取整。
std::int64_t blockStart(int coordinate, std::int64_t dimension)
{
    const std::int64_t remainder = coordinate % dimension;
    return coordinate - remainder - (remainder < 0 ? dimension : 0);
}

// 先按网格包围盒裁剪参数区间，再按前后次序遍历占据单元并跳过空块。
template<bool firstHit>
std::optional<OccupiedVoxelHit> walk(const nanovdb::Int32Grid& grid, const IndexRay& ray,
                                     int ignoredIndex, void* context, SegmentVisitor visit)
{
    const auto& bounds = grid.indexBBox();
    if (bounds.empty() || !std::isfinite(ray.minTime) || !(ray.minTime < ray.maxTime)) return std::nullopt;

    double time = ray.minTime, limit = ray.maxTime;
    int entryAxis = -1;
    bool moving = false;
    std::array<double, 3> entryTimes{};
    entryTimes.fill(-infinity);
    for (int axis = 0; axis < 3; ++axis) {
        const double origin = ray.origin[axis], direction = ray.direction[axis];
        const double low = bounds.min()[axis], high = static_cast<double>(bounds.max()[axis]) + 1;
        if (!std::isfinite(origin) || !std::isfinite(direction)) return std::nullopt;
        if (direction == 0) {
            if (origin < low || origin >= high) return std::nullopt;
            continue;
        }
        moving = true;
        const double lowTime = (low - origin) / direction;
        const double highTime = (high - origin) / direction;
        const double nearTime = (std::min)(lowTime, highTime);
        entryTimes[axis] = nearTime;
        if (nearTime >= time && (nearTime > time || entryAxis < 0)) {
            time = nearTime;
            entryAxis = axis;
        }
        limit = (std::min)(limit, (std::max)(lowTime, highTime));
    }
    if (!moving || !(time < limit)) return std::nullopt;

    nanovdb::Coord coordinate;
    for (int axis = 0; axis < 3; ++axis) {
        const double direction = ray.direction[axis];
        const double cell = entryTimes[axis] == time
            ? (direction > 0 ? bounds.min()[axis] : bounds.max()[axis])
            : enteredCell(std::fma(time, direction, ray.origin[axis]), direction);
        if (!(cell >= bounds.min()[axis] && cell <= bounds.max()[axis])) return std::nullopt;
        coordinate[axis] = static_cast<int>(cell);
    }

    auto access = grid.getAccessor();
    while (time < limit) {
        const int index = access.getValue(coordinate);
        const int normalSign = entryAxis < 0 ? 0 : ray.direction[entryAxis] > 0 ? -1 : 1;
        if constexpr (firstHit) {
            if (index >= 0 && index != ignoredIndex)
                return OccupiedVoxelHit{index, coordinate, time, entryAxis, normalSign};
        }
        const int entered = entryAxis;
        // Even a uniform occupied NanoVDB tile must be integrated cell by cell.
        const auto dimension = !firstHit && index >= 0 ? std::int64_t{1} : static_cast<std::int64_t>(access.getDim(coordinate, ray));
        std::array<std::int64_t, 3> planes{};
        std::array<double, 3> crossings{};
        crossings.fill(infinity);
        double next = limit;
        entryAxis = -1;
        for (int axis = 0; axis < 3; ++axis) {
            const double direction = ray.direction[axis];
            if (direction == 0) continue;
            planes[axis] = blockStart(coordinate[axis], dimension) + (direction > 0 ? dimension : 0);
            crossings[axis] = (static_cast<double>(planes[axis]) - ray.origin[axis]) / direction;
            if (crossings[axis] < next) {
                next = crossings[axis];
                entryAxis = axis;
            }
        }
        if constexpr (!firstHit) {
            if (index >= 0 && next > time && !visit(context, {index, coordinate, time, entered, normalSign}, next))
                return std::nullopt;
        }
        if (entryAxis < 0) break;

        time = (std::max)(time, next);
        for (int axis = 0; axis < 3; ++axis) {
            const double direction = ray.direction[axis];
            double cell = crossings[axis] == next
                ? static_cast<double>(planes[axis] - (direction < 0 ? 1 : 0))
                : enteredCell(std::fma(time, direction, ray.origin[axis]), direction);
            // Division selects the crossing and FMA reconstructs the other
            // coordinates. Rounding at a corner must never re-enter a cell
            // that the ray already left along another axis.
            if (direction > 0) cell = (std::max)(cell, static_cast<double>(coordinate[axis]));
            if (direction < 0) cell = (std::min)(cell, static_cast<double>(coordinate[axis]));
            if (!(cell >= bounds.min()[axis] && cell <= bounds.max()[axis])) return std::nullopt;
            coordinate[axis] = static_cast<int>(cell);
        }
    }
    return std::nullopt;
}

} // namespace

// 查找第一个未被忽略的占据体元，未命中时返回空值。
std::optional<OccupiedVoxelHit> traceOccupiedVoxel(const nanovdb::Int32Grid& grid, const IndexRay& ray,
                                                  int ignoredIndex)
{
    return walk<true>(grid, ray, ignoredIndex, nullptr, nullptr);
}

// 仅在提供回调时执行逐段遍历，回调可在不透明表面提前停止。
void visitVoxelSegments(const nanovdb::Int32Grid& grid, const IndexRay& ray,
                        void* context, SegmentVisitor visit)
{
    if (visit) walk<false>(grid, ray, -1, context, visit);
}

} // namespace histream::voxelrt
