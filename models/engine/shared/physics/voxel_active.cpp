// ==========================================================================
// 文件：voxel_active.cpp
// 功能：体元模式激光雷达与毫米波雷达的场景模型（NanoVDB 逐格 DDA），接口与物理见 voxel_active.h。
// ==========================================================================

#include "voxel_active.h"

#include "lidar.h"
#include "mmwave_radar.h"
#include "../shader/histream/lidf_common.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace histream::active {
namespace {

using raytracing::Vector3;
namespace vs = mw3d::voxelscene;

constexpr int kMuBins = 64;
constexpr double kMaxSubstepDepth = 0.05;  // 浑浊介质子步最大光深
constexpr int kMaxSubsteps = 256;
constexpr double kSelfHitSkipVoxels = 1.0e-3;  // 2026-12-15：毫米波射线起点最小步长（体元索引单位）

// 冠层在天顶余弦 μ 处的投影 G(μ) 与截获叶片平均 |cos| κ(μ)（64 档表，按 |dir.y| 查）。
struct CanopyTable {
    std::array<double, kMuBins> g{};
    std::array<double, kMuBins> kappa{};
    int structureType{0};
};

// 按叶倾角分布预计算各冠层在离散入射方向上的投影参数。
std::vector<CanopyTable> buildCanopyTables(const std::vector<Canopy>* canopies)
{
    std::vector<CanopyTable> tables;
    if (!canopies) return tables;
    for (const auto& c : *canopies) {
        CanopyTable t;
        t.structureType = c.structureType;
        for (int k = 0; k < kMuBins; ++k) {
            const double mu = (k + 0.5) / kMuBins;
            if (c.lidfValid) {
                const double g = std::max(1.0e-6, static_cast<double>(lidf::lidfProjection(c.lidf, static_cast<float>(mu))));
                double e2 = 0.0;
                for (int i = 0; i < LIDF_CLASS_COUNT; ++i) {
                    const double cl = lidf::LIDF_CLASS_COS[i], sl = lidf::LIDF_CLASS_SIN[i];
                    e2 += c.lidf[i] * (cl * cl * mu * mu + 0.5 * sl * sl * (1.0 - mu * mu));
                }
                t.g[static_cast<std::size_t>(k)] = g;
                t.kappa[static_cast<std::size_t>(k)] = std::clamp(e2 / g, 0.0, 1.0);
            } else {
                // 常数 G（含球形分布 G = 0.5）：截获叶片的平均 |cos| 取球形分布的精确值 2/3。
                t.g[static_cast<std::size_t>(k)] = std::isfinite(c.G) && c.G > 0.0f ? static_cast<double>(c.G) : 0.5;
                t.kappa[static_cast<std::size_t>(k)] = 2.0 / 3.0;
            }
        }
        tables.push_back(t);
    }
    return tables;
}

// 体元坐标与地面：世界（米，场景中心为水平原点）↔ 体元索引。
class VoxelFrame : public rayscene::ActiveGeometry {
public:
    // 校验体元网格和关联表，建立传感器共用的坐标与地面高度参考。
    VoxelFrame(const mw3d::VoxelSceneView& view, double sizeNorth, double sizeEast)
        : m_view(view), m_sizeNorth(std::max(0.01, sizeNorth)), m_sizeEast(std::max(0.01, sizeEast))
    {
        if (!view.grid || !view.voxels || !view.meshes || !view.instances || view.voxels->empty())
            throw std::runtime_error("voxel scene is empty");
        m_length = std::max(1.0e-4, static_cast<double>(view.voxelLengthM));
        m_halfX = std::floor(view.voxelSizeXzy.x / 2.0 + 0.5);
        m_halfZ = std::floor(view.voxelSizeXzy.z / 2.0 + 0.5);
        const auto& bounds = view.grid->indexBBox();
        m_topIndex = static_cast<double>(bounds.max()[1]) + 1.0;
        m_groundMesh = view.instances->empty() ? -1 : static_cast<int>((*view.instances)[0].meshId);
        m_centreGround = groundHeightImpl(0.5 * m_sizeNorth, 0.5 * m_sizeEast, std::numeric_limits<double>::quiet_NaN());
        m_hasGround = std::isfinite(m_centreGround);
        if (!m_hasGround) m_centreGround = 0.0;
        m_canopies = buildCanopyTables(view.canopies);
    }

    // 读取体元域北向实际跨度。
    double sizeNorth() const override { return m_sizeNorth; }
    // 读取体元域东向实际跨度。
    double sizeEast() const override { return m_sizeEast; }
    // 判断是否已识别出可测高的地面。
    bool hasGround() const override { return m_hasGround; }
    // 返回预计算的场景中心地面高程。
    double centreGround() const override { return m_centreGround; }
    // 查询体元地面高度，无有效高程时采用备用值。
    double groundHeight(double north, double east, double fallback) const override
    {
        const double y = groundHeightImpl(north, east, fallback);
        return std::isfinite(y) ? y : fallback;
    }

    // 借出网格、体元及材质索引的只读场景视图。
    const mw3d::VoxelSceneView& view() const { return m_view; }
    // 返回世界距离与索引空间之间换算所需的体元边长。
    double length() const { return m_length; }
    // minTimeVoxels：起点最小步长（体元索引单位）。2026-12-15：毫米波二次射线从表面出发，需体元尺度的
    // 最小步长避免立即命中自身（与 voxel_microwave.cpp 二次射线 minTime = 1e-3 体元同一做法）。
    voxelrt::IndexRay indexRay(const Vector3& origin, const Vector3& dir, double maxRangeM, double minTimeVoxels = 0.0) const
    {
        return {{origin[0] / m_length + m_halfX, origin[1] / m_length, origin[2] / m_length + m_halfZ},
                {dir[0], dir[1], dir[2]}, minTimeVoxels, maxRangeM / m_length};
    }
    // 校验网格编号并判断其是否对应地面。
    bool isGroundMesh(int meshId) const { return meshId >= 0 && meshId == m_groundMesh; }
    // 按冠层编号查预计算表，索引无效时不返回表项。
    const CanopyTable* canopy(const MeshLink& mesh) const
    {
        return mesh.canopyId >= 0 && static_cast<std::size_t>(mesh.canopyId) < m_canopies.size()
            ? &m_canopies[static_cast<std::size_t>(mesh.canopyId)] : nullptr;
    }
    // 植被网格的冠层是否为刚体（structureType 1：树干/枝条等，按不透明表面处理）。
    bool rigid(const MeshLink& mesh) const
    {
        const CanopyTable* c = canopy(mesh);
        return mesh.type == static_cast<int>(Type::VEGETATION) && c && c->structureType == 1;
    }
    // 根据方向余弦绝对值查找受限的离散角度分箱。
    static std::size_t muBin(double mu) { return static_cast<std::size_t>(std::clamp(static_cast<int>(std::abs(mu) * kMuBins), 0, kMuBins - 1)); }

private:
    struct GroundProbe {
        const VoxelFrame* frame;
        double y{std::numeric_limits<double>::quiet_NaN()};
        double top{0.0};
    };
    // 在遍历占据区间时筛选地面命中，忽略上方非地面对象。
    static bool visitGround(void* context, const voxelrt::OccupiedVoxelHit& hit, double)
    {
        auto& probe = *static_cast<GroundProbe*>(context);
        const auto& view = probe.frame->m_view;
        const std::size_t cell = vs::resolveSurfaceCell(*view.voxels, hit);
        if (cell >= view.voxels->size()) return true;
        if (!probe.frame->isGroundMesh(vs::meshIdForVoxel(view, cell))) return true;
        probe.y = (probe.top - hit.time) * probe.frame->m_length;
        return false;
    }
    // 将工程位置转换为索引空间的垂直射线，提取地面高程。
    double groundHeightImpl(double north, double east, double fallback) const
    {
        if (m_groundMesh < 0) return fallback;
        const Vector3 w = world(north, east, 0.0);
        GroundProbe probe{this};
        probe.top = m_topIndex + 1.0;
        const voxelrt::IndexRay ray{{w[0] / m_length + m_halfX, probe.top, w[2] / m_length + m_halfZ}, {0.0, -1.0, 0.0}, 0.0};
        voxelrt::visitVoxelSegments(*m_view.grid, ray, &probe, visitGround);
        return std::isfinite(probe.y) ? probe.y : fallback;
    }

    mw3d::VoxelSceneView m_view;
    double m_sizeNorth, m_sizeEast;
    double m_length{1.0};
    double m_halfX{0.0}, m_halfZ{0.0};
    double m_topIndex{1.0};
    int m_groundMesh{-1};
    double m_centreGround{0.0};
    bool m_hasGround{false};
    std::vector<CanopyTable> m_canopies;
};

// 体元表面类别：刚体植被（木质）按 Wood；其余按 mw3d::voxelscene::classifyVoxel。
mw3d::SurfaceKind surfaceKind(const VoxelFrame& frame, int meshId, const MeshLink& mesh)
{
    if (frame.rigid(mesh)) return mw3d::SurfaceKind::Wood;
    return vs::classifyVoxel(frame.view(), meshId);
}

// ---------------------------------------------------------------- 激光雷达
class VoxelLidarScene final : public lidar::SceneModel {
public:
    // 绑定共用体元坐标系与激光波长的材质光学表。
    VoxelLidarScene(const VoxelFrame& frame, const std::vector<std::array<double, 2>>& optics)
        : m_frame(frame), m_optics(optics) {}
    // 将北向场景尺度传递给激光扫描规划器。
    double sizeNorth() const override { return m_frame.sizeNorth(); }
    // 将东向场景尺度传递给激光扫描规划器。
    double sizeEast() const override { return m_frame.sizeEast(); }
    // 向激光扫描器报告是否存在地面参考。
    bool hasGround() const override { return m_frame.hasGround(); }
    // 为激光平台高度提供场景中心高程。
    double centreGround() const override { return m_frame.centreGround(); }
    // 通过共用体元坐标系查询激光航线上指定位置的高程。
    double groundHeight(double north, double east, double fallback) const override { return m_frame.groundHeight(north, east, fallback); }

    // 把光斑子射线转换到网格空间，按占据区间累计激光回波。
    void traceSubRay(const Vector3& origin, const Vector3& dir, double weight, double maxRange, bool leafTransmission,
                     int, std::vector<lidar::SubRayReturn>& out) const override
    {
        Walk walk{this, dir, weight, maxRange, leafTransmission, &out};
        const auto ray = m_frame.indexRay(origin, dir, maxRange);
        voxelrt::visitVoxelSegments(*m_frame.view().grid, ray, &walk, visit);
    }

private:
    struct Walk {
        const VoxelLidarScene* scene;
        Vector3 dir;
        double weight;
        double maxRange;
        bool leafTransmission;
        std::vector<lidar::SubRayReturn>* out;
        // 2026-12-15：改为直接递推双程透过率 T2（原为单程 energy 再平方，等价于去回独立穿过冠层）。
        // 单站激光雷达处于热点几何，经间隙下行必经同一间隙返回；泊松浑浊介质的期望双程透过率
        // E[τ^{2K}] = exp(-G·LAD·L·(1-τ²))，逐子步 T2 *= pass + intercepted·τ²（与 MeshSceneModel 逐叶片 Πτ² 期望一致）。
        double twoWay{1.0};
    };
    // 2026-12-15：双程透过率终止阈值（= 原单程 1e-4 的平方，与 MeshSceneModel 单程 energy<1e-4 同一判据）。
    static constexpr double kMinTwoWay = 1.0e-8;
    // 按网格光谱编号读取激光反射与透射参数。
    std::array<double, 2> optics(const MeshLink& mesh) const
    {
        if (mesh.spectralId >= 0 && static_cast<std::size_t>(mesh.spectralId) < m_optics.size())
            return m_optics[static_cast<std::size_t>(mesh.spectralId)];
        return {0.2, 0.0};
    }
    // 处理单个激光穿越区间，根据材质和剩余能量决定是否继续传播。
    static bool visit(void* context, const voxelrt::OccupiedVoxelHit& hit, double exitTime)
    {
        auto& w = *static_cast<Walk*>(context);
        const VoxelFrame& frame = w.scene->m_frame;
        const auto& view = frame.view();
        const std::size_t cell = vs::resolveSurfaceCell(*view.voxels, hit);
        if (cell >= view.voxels->size()) return true;
        const int meshId = vs::meshIdForVoxel(view, cell);
        if (meshId < 0) return true;
        const MeshLink& mesh = (*view.meshes)[static_cast<std::size_t>(meshId)];
        if (vs::isParticipatingSmokeOrFog(view, mesh)) return true;  // 参与介质对激光透明（与微波同一约定）
        const double entry = hit.time * frame.length();
        if (entry > w.maxRange) return false;
        const mw3d::SurfaceKind kind = surfaceKind(frame, meshId, mesh);
        const auto rt = w.scene->optics(mesh);
        const double rho = std::clamp(rt[0], 0.0, 1.0);
        if (kind == mw3d::SurfaceKind::Vegetation) {
            const double length = std::max(0.0, exitTime - hit.time) * frame.length();
            const double lad = vs::voxelLad(view, cell, mesh);
            if (!(length > 0.0) || !(lad > 0.0)) return true;
            const CanopyTable* table = frame.canopy(mesh);
            const std::size_t bin = VoxelFrame::muBin(w.dir[1]);
            const double g = table ? table->g[bin] : 0.5;
            const double kappa = table ? table->kappa[bin] : 2.0 / 3.0;
            const double tau = w.leafTransmission ? std::clamp(rt[1], 0.0, 1.0) : 0.0;
            const double depth = g * lad * length;
            const int steps = std::clamp(static_cast<int>(std::ceil(depth / kMaxSubstepDepth)), 1, kMaxSubsteps);
            const double ds = length / steps;
            const double pass = std::exp(-g * lad * ds);
            const double intercepted = 1.0 - pass;
            for (int i = 0; i < steps; ++i) {
                const double range = entry + (i + 0.5) * ds;
                if (range > w.maxRange) return false;
                // 2026-12-15：贡献 = weight·T2(进入该子步前)·ρ·κ·截获比例；随后按双程口径衰减。
                const double value = w.weight * w.twoWay * rho * kappa * intercepted;
                if (value > 0.0 && std::isfinite(value))
                    w.out->push_back({range, value, static_cast<int>(mw3d::SurfaceKind::Vegetation), false});
                w.twoWay *= pass + intercepted * tau * tau;
                if (w.twoWay < kMinTwoWay) return false;
            }
            return true;
        }
        // 不透明体元：体元面法向的 ρ|cos|，停止。
        const glm::vec3 d(static_cast<float>(w.dir[0]), static_cast<float>(w.dir[1]), static_cast<float>(w.dir[2]));
        const glm::vec3 n = vs::resolveNormal((*view.voxels)[cell], hit, d);
        const double cosine = std::abs(static_cast<double>(glm::dot(n, d)));
        const double value = w.weight * w.twoWay * rho * cosine;  // 2026-12-15：双程透过率 T2 直接相乘（不再平方）
        if (value > 0.0 && std::isfinite(value))
            w.out->push_back({entry, value, static_cast<int>(kind), frame.isGroundMesh(meshId)});
        return false;
    }

    const VoxelFrame& m_frame;
    const std::vector<std::array<double, 2>>& m_optics;
};

// ---------------------------------------------------------------- 毫米波雷达
class VoxelScatterScene final : public mmwave::ScatterScene {
public:
    // 绑定毫米波散射场景并统计土壤含水量来源与范围。
    explicit VoxelScatterScene(const VoxelFrame& frame) : m_frame(frame)
    {
        // 2026-12-15：土壤体元的含水量来源与范围（与表面散射同一取值 vs::voxelSoilMoisture），写入摘要 sceneDiagnostics。
        const auto& view = frame.view();
        std::size_t count = 0, perVoxel = 0;
        double low = std::numeric_limits<double>::infinity(), high = -low, sum = 0.0;
        if (view.voxels && view.meshes) for (std::size_t cell = 0; cell < view.voxels->size(); ++cell) {
            const int meshId = vs::meshIdForVoxel(view, cell);
            if (meshId < 0 || !(*view.voxels)[cell].isValid) continue;
            const MeshLink& mesh = (*view.meshes)[static_cast<std::size_t>(meshId)];
            if (surfaceKind(frame, meshId, mesh) != mw3d::SurfaceKind::Soil) continue;
            const double moisture = vs::voxelSoilMoisture(view, cell, mesh);
            ++count;
            if (view.voxelSoilMoisture && cell < view.voxelSoilMoisture->size() && (*view.voxelSoilMoisture)[cell] >= 0.0f) ++perVoxel;
            low = std::min(low, moisture);
            high = std::max(high, moisture);
            sum += moisture;
        }
        std::ostringstream js;
        js << std::setprecision(8) << "{\"soilMoisture\": {\"source\": \""
           << (perVoxel ? "per-voxel soil water columns (configuration.scene.soilWater)" : "material / BSM SMC")
           << "\", \"soilVoxels\": " << count << ", \"perVoxelValues\": " << perVoxel;
        if (count) js << ", \"min\": " << low << ", \"max\": " << high << ", \"mean\": " << sum / double(count);
        js << "}}";
        m_summary = js.str();
        std::cout << "MMWAVE\tsoilMoisture\t" << m_summary << std::endl;
    }
    // 返回场景装配时生成的微波诊断 JSON。
    std::string summaryJson() const override { return m_summary; }
    // 向毫米波路径规划器提供北向跨度。
    double sizeNorth() const override { return m_frame.sizeNorth(); }
    // 向毫米波路径规划器提供东向跨度。
    double sizeEast() const override { return m_frame.sizeEast(); }
    // 判断毫米波平台是否可使用地面高程。
    bool hasGround() const override { return m_frame.hasGround(); }
    // 读取毫米波平台共用的中心参考高程。
    double centreGround() const override { return m_frame.centreGround(); }
    // 按毫米波平台位置查询高程，由共用坐标系处理缺测。
    double groundHeight(double north, double east, double fallback) const override { return m_frame.groundHeight(north, east, fallback); }

    // 沿毫米波射线遍历体元，回调植被散射并保留不透明面命中。
    mmwave::SurfaceHit walk(const Vector3& origin, const Vector3& dir, double maxRange, int,
                            const mmwave::VegetationVisitor& onVegetation) const override
    {
        Walk w{this, origin, dir, maxRange, &onVegetation, {}};
        // 2026-12-15：最小步长 1e-3 体元（原 0），避免二次射线在倾斜法向下从起点体元立即命中自身。
        const auto ray = m_frame.indexRay(origin, dir, maxRange, kSelfHitSkipVoxels);
        voxelrt::visitVoxelSegments(*m_frame.view().grid, ray, &w, visit);
        return w.result;
    }

private:
    struct Walk {
        const VoxelScatterScene* scene;
        Vector3 origin, dir;
        double maxRange;
        const mmwave::VegetationVisitor* onVegetation;
        mmwave::SurfaceHit result;
    };
    // 按命中材质决定累计体散射还是在刚性表面结束遍历。
    static bool visit(void* context, const voxelrt::OccupiedVoxelHit& hit, double exitTime)
    {
        auto& w = *static_cast<Walk*>(context);
        const VoxelFrame& frame = w.scene->m_frame;
        const auto& view = frame.view();
        const std::size_t cell = vs::resolveSurfaceCell(*view.voxels, hit);
        if (cell >= view.voxels->size()) return true;
        const int meshId = vs::meshIdForVoxel(view, cell);
        if (meshId < 0) return true;
        const MeshLink& mesh = (*view.meshes)[static_cast<std::size_t>(meshId)];
        if (vs::isParticipatingSmokeOrFog(view, mesh)) return true;
        const double entry = hit.time * frame.length();
        if (entry > w.maxRange) return false;
        const mw3d::SurfaceKind kind = surfaceKind(frame, meshId, mesh);
        if (kind == mw3d::SurfaceKind::Vegetation) {
            const double length = std::max(0.0, exitTime - hit.time) * frame.length();
            const double lad = vs::voxelLad(view, cell, mesh);
            // 沿射线叶面积 = LAD × 段长（与体元主动微波 SAR 同一折算），距离取段中点，展宽 = 段长。
            if (length > 0.0 && lad > 0.0 && *w.onVegetation) (*w.onVegetation)(entry + 0.5 * length, lad * length, length);
            return true;
        }
        // 2026-12-15：射线起点已在不透明体元内部（entry axis = -1，二次射线从表面体元出发、平滑法向倾斜时出现），
        // 该体元就是出发面自身，跳过而不是当作命中（否则二面角射线立即自相交，距离≈0）。
        if (hit.axis < 0) return true;
        const glm::vec3 d(static_cast<float>(w.dir[0]), static_cast<float>(w.dir[1]), static_cast<float>(w.dir[2]));
        const glm::vec3 n = vs::resolveNormal((*view.voxels)[cell], hit, d);
        auto& s = w.result;
        s.hit = true;
        s.props.kind = static_cast<int>(kind);
        s.props.soilMoisture = kind == mw3d::SurfaceKind::Soil ? vs::voxelSoilMoisture(view, cell, mesh) : 0.25;
        s.props.temperatureK = vs::voxelTemperatureK(view, cell, mesh);
        s.ground = frame.isGroundMesh(meshId);
        s.distance = entry;
        s.point = {w.origin[0] + w.dir[0] * entry, w.origin[1] + w.dir[1] * entry, w.origin[2] + w.dir[2] * entry};
        s.normal = {n.x, n.y, n.z};
        return false;
    }

    const VoxelFrame& m_frame;
    std::string m_summary;  // 2026-12-15
};

}  // namespace

// 只为已启用的传感器装配体元场景，复用激光及毫米波模拟入口。
void runVoxelActiveSensors(const VoxelActiveRequest& request)
{
    if (!request.lidar.enabled && !request.mmwave.enabled) return;
    std::unique_ptr<VoxelFrame> frame;
    try {
        frame = std::make_unique<VoxelFrame>(request.view, request.sizeNorth, request.sizeEast);
    } catch (const std::exception& error) {
        std::cerr << request.tag << ": warning: LiDAR/mmWave were not simulated (" << error.what() << ")\n";
        return;
    }
    if (request.lidar.enabled) try {
        std::cout << "LIDAR\t开始激光雷达点云模拟（体元，平台 " << lidar::platformName(request.lidar.platform)
                  << "，波长 " << request.lidar.wavelengthNm << " nm）" << std::endl;
        const VoxelLidarScene scene(*frame, request.laserOptics);
        const auto result = lidar::simulate(request.lidar, scene, request.outputDirectory, request.threads);
        std::cout << "LIDAR\t完成：脉冲 " << result.pulses << "，有回波 " << result.pulsesWithReturn << "，点数 " << result.points << std::endl;
        for (const auto& file : result.files) std::cout << "LIDAR\t输出 " << file << std::endl;
        for (const auto& warning : result.warnings) std::cerr << request.tag << ": warning: LiDAR: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << request.tag << ": warning: LiDAR simulation failed (" << error.what() << "); continuing\n";
    }
    if (request.mmwave.enabled) try {
        if (request.mmwave.surface.bands.empty()) throw std::runtime_error("surface band is invalid");
        std::cout << "MMWAVE\t开始毫米波雷达点云模拟（体元，平台 " << mmwave::platformName(request.mmwave.platform) << "，"
                  << request.mmwave.frequencyGHz << " GHz）" << std::endl;
        const VoxelScatterScene scene(*frame);
        const auto result = mmwave::simulate(request.mmwave, scene, request.outputDirectory, request.threads);
        std::cout << "MMWAVE\t完成：" << result.frames << " 帧，每帧射线 " << result.raysPerFrame << "，检测点 " << result.detections << std::endl;
        for (const auto& file : result.files) std::cout << "MMWAVE\t输出 " << file << std::endl;
        for (const auto& warning : result.warnings) std::cerr << request.tag << ": warning: mmWave: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << request.tag << ": warning: mmWave radar simulation failed (" << error.what() << "); continuing\n";
    }
}

}  // namespace histream::active
