// CPU 体元求交接口；射线使用索引坐标，命中与离开时刻均为射线参数而非物理距离。

#pragma once

#include "../../thirdparty/histream/src/NanoVDB.h"

#include <array>
#include <limits>
#include <optional>

namespace histream::voxelrt {

struct IndexRay {
    std::array<double, 3> origin;
    std::array<double, 3> direction;
    double minTime = 0;
    double maxTime = std::numeric_limits<double>::infinity();
};

struct OccupiedVoxelHit {
    int index;
    nanovdb::Coord cell;
    double time;
    int axis;
    int normalSign;
};

// Visit occupied intervals front to back without re-entering the grid for every
// leaf. Return false from the visitor to stop at an opaque surface / cutoff.
// Times are ray parameters: multiply (exitTime - hit.time) by |direction| for length.
using SegmentVisitor = bool (*)(void* context, const OccupiedVoxelHit& hit, double exitTime);
void visitVoxelSegments(const nanovdb::Int32Grid& grid, const IndexRay& ray,
                        void* context, SegmentVisitor visit);

// Trace half-open cells [i,i+1) in NanoVDB index space. The entry axis is -1
// when the segment starts inside a cell. Negative grid values are empty.
std::optional<OccupiedVoxelHit> traceOccupiedVoxel(const nanovdb::Int32Grid& grid, const IndexRay& ray,
                                                  int ignoredIndex = -1);

} // namespace histream::voxelrt
