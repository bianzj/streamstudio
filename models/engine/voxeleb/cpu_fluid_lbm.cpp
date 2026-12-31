// VoxelEB CPU D3Q19 流场：以双缓冲推进粒子分布、风速和温湿烟标量，供地表交换与栅格输出采样。

#include "cpu_fluid_lbm.h"

#include "../shared/compute/cpu_executor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace histream::voxeleb {
namespace {

constexpr std::array<FluidIndex, 19> directions{{
    {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
    {1, 1, 0}, {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 0, 1}, {-1, 0, -1}, {1, 0, -1},
    {-1, 0, 1}, {0, 1, 1}, {0, -1, -1}, {0, 1, -1}, {0, -1, 1}}};
constexpr std::array<int, 19> opposite{0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
constexpr float boundarySpeedEpsilon = 1.0e-5f;

// 允许整数格子方向与浮点速度混合求三维内积。
template <typename A, typename B>
float dot(const std::array<A, 3>& a, const std::array<B, 3>& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// 统一缩放三个分量，保持方向间的比例。
FluidVector scaled(const FluidVector& vector, float scale)
{
    return {vector[0] * scale, vector[1] * scale, vector[2] * scale};
}

// 按向量模长限幅；非有限模长按零向量处理。
FluidVector limited(FluidVector vector, float limit)
{
    const float squared = dot(vector, vector);
    const double speed = std::isfinite(squared) ? std::sqrt(squared) : std::hypot(
        static_cast<double>(vector[0]), static_cast<double>(vector[1]), static_cast<double>(vector[2]));
    // 2026-12-05 与 GPU（fluid_lbm.comp 对非有限值重置并继续）对齐：非有限的速度/加速度当作 0，不再抛异常中止整次运行。
    if (!std::isfinite(speed)) return FluidVector{};
    return speed > limit ? scaled(vector, static_cast<float>(limit / speed)) : vector;
}

// 依次区分静止、轴向和对角方向的 D3Q19 权重。
float weight(int direction)
{
    return direction == 0 ? 1.0f / 3.0f : direction < 7 ? 1.0f / 18.0f : 1.0f / 36.0f;
}

// 由密度与格子速度的二阶展开求指定方向的平衡分布。
float equilibrium(int direction, float density, const FluidVector& velocity)
{
    const float cosVelocity = dot(directions[direction], velocity);
    return weight(direction) * density * (1.0f + 3.0f * cosVelocity + 4.5f * cosVelocity * cosVelocity - 1.5f * dot(velocity, velocity));
}

// 三轴均须落在从零开始的半开区间内。
bool inside(const FluidIndex& dimensions, const FluidIndex& index)
{
    return index[0] >= 0 && index[0] < dimensions[0] && index[1] >= 0 && index[1] < dimensions[1] &&
        index[2] >= 0 && index[2] < dimensions[2];
}

// 将格点展平为 x 最快、z 次之、y 分层的连续索引。
std::size_t linear(const FluidIndex& dimensions, const FluidIndex& index)
{
    return index[0] + static_cast<std::size_t>(dimensions[0]) * (index[2] + static_cast<std::size_t>(dimensions[2]) * index[1]);
}

// 将线性下标拆回 x、y、z 坐标，与 linear 的布局互逆。
FluidIndex discrete(const FluidIndex& dimensions, std::size_t index)
{
    const std::size_t layer = static_cast<std::size_t>(dimensions[0]) * dimensions[2];
    return {static_cast<int>(index % dimensions[0]), static_cast<int>(index / layer), static_cast<int>((index % layer) / dimensions[0])};
}

// 按边界格或越界格求水平外法线，角点合成后限为单位长度。
FluidVector normal(const FluidIndex& dimensions, const FluidIndex& index, bool outside)
{
    FluidVector result{};
    for (const int axis : {0, 2}) {
        if (outside ? index[axis] < 0 : index[axis] == 0) result[axis] -= 1.0f;
        if (outside ? index[axis] >= dimensions[axis] : index[axis] == dimensions[axis] - 1) result[axis] += 1.0f;
    }
    return limited(result, 1.0f);
}

// 校验逐层背景场、格距、时间步和速度限制，拒绝无效物理参数。
void validateParameters(const FluidIndex& dimensions, const FluidParametersCpu& p,
                        const std::vector<FluidScalars>& backgroundByHeight)
{
    if (backgroundByHeight.size() != static_cast<std::size_t>(dimensions[1]) ||
        !(p.timestep > 0.0f && p.latticeVelocityScale > 0.0f && p.latticeVelocityLimit > 0.0f && p.maxPhysicalSpeed > 0.0f))
        throw std::invalid_argument("D3Q19 requires one background state per level and positive timestep and speed limits");
    for (int axis = 0; axis < 3; ++axis) {
        if (!(p.spacing[axis] > 0.0f) || !std::isfinite(p.spacing[axis]) || !std::isfinite(p.ambientWind[axis]))
            throw std::invalid_argument("D3Q19 requires finite wind and positive cell spacing");
    }
    for (const auto value : {p.timestep, p.buoyancy, p.vegetationDrag, p.thermalCoupling, p.diffusivity,
                             p.smokeEmission, p.latticeVelocityScale, p.latticeVelocityLimit, p.maxPhysicalSpeed}) {
        if (!std::isfinite(value) || value < 0.0f) throw std::invalid_argument("D3Q19 expects finite nonnegative parameters");
    }
    for (const auto& scalar : backgroundByHeight) {
        if (!(scalar.temperatureK >= 150.0f && scalar.temperatureK <= 2000.0f) ||
            !std::isfinite(scalar.vaporHpa) || scalar.vaporHpa < 0.0f || !(scalar.smoke >= 0.0f && scalar.smoke <= 1.0f))
            throw std::invalid_argument("D3Q19 atmosphere must have finite temperature, humidity and smoke");
    }
}

// 对邻格做三线性插值；可排除固体后重新归一，无有效权重时返回零向量。
template <typename Read>
FluidVector interpolate(const FluidIndex& dimensions, const std::vector<FluidCellBoundary>& boundaries,
                        const FluidVector& position, bool excludeSolids, Read&& read)
{
    FluidVector probability{};
    FluidIndex first{}, last{};
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(position[axis])) return {};
        const float bounded = std::clamp(position[axis], 0.0f, static_cast<float>(dimensions[axis] - 1));
        first[axis] = static_cast<int>(std::floor(bounded));
        last[axis] = (std::min)(first[axis] + 1, dimensions[axis] - 1);
        probability[axis] = bounded - first[axis];
    }
    FluidVector result{};
    float total = 0.0f;
    for (int z = 0; z <= 1; ++z) {
        for (int y = 0; y <= 1; ++y) {
            for (int x = 0; x <= 1; ++x) {
                const auto index = linear(dimensions, {x ? last[0] : first[0], y ? last[1] : first[1], z ? last[2] : first[2]});
                if (excludeSolids && boundaries[index].kind == FluidCellKind::Solid) continue;
                const float fraction = (x ? probability[0] : 1.0f - probability[0]) *
                    (y ? probability[1] : 1.0f - probability[1]) * (z ? probability[2] : 1.0f - probability[2]);
                const auto value = read(index);
                for (int k = 0; k < 3; ++k) result[k] += fraction * value[k];
                total += fraction;
            }
        }
    }
    return total > 1.0e-6f ? scaled(result, 1.0f / total) : FluidVector{};
}

// 用受光和背阴面均温耦合地表；缺失引用或温度越界时取备用值。
float surfaceTemperature(const FluidCellBoundary& boundary, const std::vector<std::array<float, 2>>& surfaces, float fallback)
{
    if (boundary.surfaceIndex < 0 || static_cast<std::size_t>(boundary.surfaceIndex) >= surfaces.size()) return fallback;
    const auto& values = surfaces[boundary.surfaceIndex];
    const float coupled = 0.5f * (values[0] + values[1]);
    return coupled >= 150.0f && coupled <= 2000.0f ? coupled : fallback;
}

} // namespace

// 检查格网与边界尺寸，由分层背景和初始风场建立平衡分布。
CpuFluidLattice::CpuFluidLattice(FluidIndex dimensions, std::vector<FluidCellBoundary> boundaries,
    const FluidParametersCpu& parameters, const std::vector<FluidScalars>& backgroundByHeight, int threads)
    : m_dimensions(dimensions), m_boundaries(std::move(boundaries))
{
    std::size_t count = 1;
    for (const int extent : dimensions) {
        if (extent <= 0 || count > m_current.max_size() / static_cast<std::size_t>(extent))
            throw std::invalid_argument("D3Q19 dimensions must be positive and fit in host address space");
        count *= static_cast<std::size_t>(extent);
    }
    if (m_boundaries.size() != count) throw std::invalid_argument("D3Q19 grid and boundary counts disagree");
    validateParameters(dimensions, parameters, backgroundByHeight);
    m_current.resize(count);
    m_next.resize(count);
    const float scale = (std::max)(parameters.latticeVelocityScale, 1.0f);
    const auto ambient = limited(scaled(parameters.ambientWind, 1.0f / scale), std::clamp(parameters.latticeVelocityLimit, 0.01f, 0.18f));
    cpu::parallelRanges(count, 128, threads, [&](std::size_t begin, std::size_t end) {
        for (auto index = begin; index < end; ++index) {
            auto& cell = m_current[index];
            const bool solid = m_boundaries[index].kind == FluidCellKind::Solid;
            const auto lattice = solid ? FluidVector{} : ambient;
            cell.velocity = solid ? FluidVector{} : parameters.ambientWind;
            cell.scalar = backgroundByHeight[discrete(dimensions, index)[1]];
            cell.density = 1.0f;
            for (int direction = 0; direction < 19; ++direction)
                cell.populations[direction] = equilibrium(direction, cell.density, lattice);
        }
    });
}

// 从当前场插值物理速度，不把固体格计入权重。
FluidVector CpuFluidLattice::sampleVelocity(const FluidVector& position) const
{
    return interpolate(m_dimensions, m_boundaries, position, true, [&](std::size_t i) { return m_current[i].velocity; });
}

// 联合插值温度、烟浓度和水汽压，是否排除固体由调用方指定。
FluidScalars CpuFluidLattice::sampleScalars(const FluidVector& position, bool omitSolids) const
{
    const auto value = interpolate(m_dimensions, m_boundaries, position, omitSolids, [&](std::size_t i) {
        const auto& scalar = m_current[i].scalar;
        return FluidVector{scalar.temperatureK, scalar.smoke, scalar.vaporHpa};
    });
    return {value[0], value[1], value[2]};
}

// 从当前格网读取邻域，更新分布和标量；全部格点完成后交换缓冲。
void CpuFluidLattice::step(const FluidParametersCpu& p, const std::vector<FluidScalars>& backgroundByHeight,
    const std::vector<std::array<float, 2>>& surfaceTemperatures, int threads)
{
    validateParameters(m_dimensions, p, backgroundByHeight);
    const float factor = (std::max)(p.latticeVelocityScale, 1.0f);
    const float limit = std::clamp(p.latticeVelocityLimit, 0.01f, 0.18f);
    const auto ambient = limited(scaled(p.ambientWind, 1.0f / factor), limit);
    const float dt = (std::max)(p.timestep, 0.001f);
    FluidVector spacing{};
    for (int axis = 0; axis < 3; ++axis) spacing[axis] = (std::max)(p.spacing[axis], 0.001f);
    const float h = (std::min)({spacing[0], spacing[1], spacing[2]});
    const float diffusion = std::clamp(p.diffusivity * dt / (std::max)(h * h, 0.001f), 0.0f, 0.25f);
    const float exchange = 1.0f - std::exp(-p.thermalCoupling * dt / 60.0f);
    const float viscosity = p.diffusivity / (std::max)(factor * spacing[0], 0.001f);
    const float omega = 1.0f / std::clamp(0.5f + 3.0f * viscosity, 0.52f, 1.95f);

    cpu::parallelRanges(m_current.size(), 64, threads, [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) {
            const auto& previous = m_current[i];
            const auto& meta = m_boundaries[i];
            auto& next = m_next[i];
            if (meta.kind == FluidCellKind::Solid) {
                next = previous;
                next.density = 1.0f;
                next.velocity = {};
                next.scalar.temperatureK = surfaceTemperature(meta, surfaceTemperatures, previous.scalar.temperatureK);
                for (int direction = 0; direction < 19; ++direction) next.populations[direction] = weight(direction);
                continue;
            }

            const auto cell = discrete(m_dimensions, i);
            const auto boundaryNormal = normal(m_dimensions, cell, false);
            const float ambientNormal = dot(p.ambientWind, boundaryNormal);
            const bool inlet = ambientNormal < -boundarySpeedEpsilon;
            const bool outlet = ambientNormal > boundarySpeedEpsilon;
            const auto& background = backgroundByHeight[cell[1]];

            std::array<float, 19> pulled{};
            float density = 0.0f;
            FluidVector momentum{};
            for (int direction = 0; direction < 19; ++direction) {
                const auto& velocity = directions[direction];
                const FluidIndex upstream{cell[0] - velocity[0], cell[1] - velocity[1], cell[2] - velocity[2]};
                const float bounce = previous.populations[opposite[direction]];
                if (inside(m_dimensions, upstream)) {
                    const auto source = linear(m_dimensions, upstream);
                    pulled[direction] = m_boundaries[source].kind == FluidCellKind::Solid ? bounce : m_current[source].populations[direction];
                } else if (upstream[1] < 0) {
                    pulled[direction] = bounce;
                } else if (upstream[1] >= m_dimensions[1]) {
                    pulled[direction] = previous.populations[direction];
                } else {
                    const float normalSpeed = dot(p.ambientWind, normal(m_dimensions, upstream, true));
                    pulled[direction] = normalSpeed < -boundarySpeedEpsilon ? equilibrium(direction, 1.0f, ambient)
                        : normalSpeed > boundarySpeedEpsilon ? previous.populations[direction] : bounce;
                }
                density += pulled[direction];
                for (int axis = 0; axis < 3; ++axis) momentum[axis] += pulled[direction] * velocity[axis];
            }
            if (!(density >= 0.2f && density <= 5.0f)) {
                density = 1.0f;
                momentum = ambient;
                for (int direction = 0; direction < 19; ++direction) pulled[direction] = equilibrium(direction, density, ambient);
            }

            const auto advectiveVelocity = scaled(limited(scaled(momentum, 1.0f / density), limit), factor);
            FluidVector departure{};
            for (int axis = 0; axis < 3; ++axis) departure[axis] = cell[axis] - advectiveVelocity[axis] * dt / spacing[axis];
            auto scalar = sampleScalars(departure, p.omitSolidScalarSamples);
            if (!(scalar.temperatureK >= 150.0f) || !std::isfinite(scalar.temperatureK)) scalar = previous.scalar;
            FluidScalars sum{};
            int neighbors = 0;
            for (int axisDirection = 1; axisDirection <= 6; ++axisDirection) {
                const auto& offset = directions[axisDirection];
                const FluidIndex neighbor{cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2]};
                if (!inside(m_dimensions, neighbor)) continue;
                const auto index = linear(m_dimensions, neighbor);
                if (m_boundaries[index].kind == FluidCellKind::Solid) continue;
                const auto& value = m_current[index].scalar;
                sum.temperatureK += value.temperatureK;
                sum.smoke += value.smoke;
                sum.vaporHpa += value.vaporHpa;
                ++neighbors;
            }
            if (neighbors > 0) {
                scalar.temperatureK = scalar.temperatureK * (1.0f - diffusion) + sum.temperatureK * (diffusion / neighbors);
                scalar.smoke = scalar.smoke * (1.0f - diffusion) + sum.smoke * (diffusion / neighbors);
                scalar.vaporHpa = scalar.vaporHpa * (1.0f - diffusion) + sum.vaporHpa * (diffusion / neighbors);
            }
            if (meta.surfaceIndex >= 0) {
                const float surface = surfaceTemperature(meta, surfaceTemperatures, scalar.temperatureK);
                scalar.temperatureK += (surface - scalar.temperatureK) * exchange;
            }
            if (meta.kind == FluidCellKind::Smoke) {
                scalar.temperatureK = meta.fixedTemperatureK > 0.0f ? meta.fixedTemperatureK : (std::max)(scalar.temperatureK, 900.0f);
                scalar.smoke += p.smokeEmission * dt;
            } else if (meta.kind == FluidCellKind::Medium) {
                if (meta.fixedTemperatureK > 0.0f) scalar.temperatureK = meta.fixedTemperatureK;
                scalar.smoke = (std::max)(scalar.smoke, 0.35f);
            }
            if (inlet) scalar = {background.temperatureK, 0.0f, background.vaporHpa};
            if (p.capVaporAtSaturation) {
                const float temperatureC = scalar.temperatureK - 273.15f;
                const float saturated = 6.107f * std::pow(10.0f, 7.5f * temperatureC / (237.3f + temperatureC));
                scalar.vaporHpa = std::clamp(scalar.vaporHpa, 0.0f, saturated);
            }
            scalar.smoke = std::clamp(scalar.smoke, 0.0f, 1.0f);
            // 与 GPU 对齐（2026-12-05）：标量场出现非有限值时退回上一步的值（再不行取背景），不抛异常。
            if (!std::isfinite(scalar.temperatureK) || !std::isfinite(scalar.smoke) || !std::isfinite(scalar.vaporHpa)) {
                const bool previousFinite = std::isfinite(previous.scalar.temperatureK) && std::isfinite(previous.scalar.smoke)
                    && std::isfinite(previous.scalar.vaporHpa);
                scalar = previousFinite ? previous.scalar : FluidScalars{background.temperatureK, 0.0f, background.vaporHpa};
            }

            FluidVector acceleration{0, p.buoyancy * (scalar.temperatureK - background.temperatureK), 0};
            if (meta.kind == FluidCellKind::Vegetation) {
                const float drag = p.vegetationDrag * (std::max)(meta.leafAreaDensity, 0.0f) * std::sqrt(dot(advectiveVelocity, advectiveVelocity));
                for (int axis = 0; axis < 3; ++axis) acceleration[axis] -= drag * advectiveVelocity[axis];
            }
            for (int axis = 0; axis < 3; ++axis) acceleration[axis] *= spacing[axis] / (factor * factor);
            acceleration = limited(acceleration, 0.25f * (std::max)(p.latticeVelocityLimit, 0.01f));
            FluidVector latticeVelocity{};
            for (int axis = 0; axis < 3; ++axis) latticeVelocity[axis] = momentum[axis] / density + 0.5f * acceleration[axis];
            latticeVelocity = limited(latticeVelocity, limit);
            if (inlet) {
                density = 1.0f;
                latticeVelocity = ambient;
            } else if (!outlet) {
                const float normalSpeed = dot(latticeVelocity, boundaryNormal);
                for (int axis = 0; axis < 3; ++axis) latticeVelocity[axis] -= normalSpeed * boundaryNormal[axis];
            }
            next.velocity = limited(scaled(latticeVelocity, factor), (std::max)(p.maxPhysicalSpeed, 0.1f));
            latticeVelocity = scaled(next.velocity, 1.0f / factor);
            next.density = density;
            next.scalar = scalar;
            const auto force = scaled(acceleration, density);
            for (int direction = 0; direction < 19; ++direction) {
                const float target = equilibrium(direction, density, latticeVelocity);
                const auto& c = directions[direction];
                const float cForce = dot(c, force);
                const float forcing = weight(direction) * (1.0f - 0.5f * omega) *
                    (3.0f * (cForce - dot(latticeVelocity, force)) + 9.0f * dot(c, latticeVelocity) * cForce);
                next.populations[direction] = inlet ? target : pulled[direction] - omega * (pulled[direction] - target) + forcing;
                // 与 GPU 的“密度异常即重置为平衡态”对齐（2026-12-05）：非有限的分布函数取平衡态，不抛异常。
                if (!std::isfinite(next.populations[direction]))
                    next.populations[direction] = std::isfinite(target) ? target : weight(direction);
            }
        }
    });
    m_current.swap(m_next);
}

} // namespace histream::voxeleb
