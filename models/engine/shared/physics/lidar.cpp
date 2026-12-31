// ==========================================================================
// 文件：lidar.cpp
// 功能：三维激光雷达点云/全波形模拟实现，接口与约定见 lidar.h、lidar_config.h。
// 流程：
//   1. resolve：按平台补全缺省（发散角、脉宽、子射线数、参考距离、量程、是否写波形）；
//   2. 场景：共用 rayscene::Scene（全场景 BVH、地面 BVH 求离地高度与平台高度基准、局部法向）+ 逐网格激光光学属性；
//   3. 扫描：把航线/站点/光斑轨道展开成“段”（每段若干脉冲），脉冲序号 → 段 → 发射点、方向、时间、扫描角；
//   4. 每个脉冲：高斯光斑按 Vogel 螺旋取 N 条子射线（径向按高斯分位数，等权），逐次命中累计
//      贡献 c = (1/N)·Π τ²·ρ·|cosθ|，按激光方程乘 T_atm²·(R_ref/R)² 与高斯脉冲卷积成全波形，
//      超过阈值的局部峰（抛物线细化）为离散回波，点位 = 发射点 + 光轴方向 × (峰值距离 + 测距噪声)；
//   5. 分块并行、按脉冲序号顺序写出 LAS 1.2（点格式 1）、可选波形与光斑指标，最后写摘要 JSON。
// 分类（ASPRS）：地面 2、植被按离地高度 3/4/5（<0.5 m / <2 m / ≥2 m）、建筑 6、水体 9、其他 1；
//   LAS user data 字节存表面类别 SurfaceCode（透明 255 不会出现），点源 ID = 航线/站点/轨道序号（从 1 起）。
// ==========================================================================

#include "lidar.h"

#include "../compute/cpu_executor.h"
#include "pointcloud_io.h"
#include "ray_scene.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace histream::lidar {
namespace {

using raytracing::Ray;
using raytracing::Vector3;

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr double kLightSpeed = 299792458.0;     // m/s
constexpr double kFwhmToSigma = 1.0 / 2.3548200450309493;
constexpr double kGoldenAngle = 2.39996322972865332;  // rad
constexpr double kRayEpsilon = 1.0e-4;
constexpr std::size_t kChunkPulses = 8192;
constexpr std::size_t kMaxWaveformBins = 1u << 18;

using pointcloud::appendBytes;
using pointcloud::jsonString;
using pointcloud::pathString;
using rayscene::add;
using rayscene::cross;
using rayscene::dot;
using rayscene::gaussian;
using rayscene::mul;
using rayscene::neu;
using rayscene::normalized;
using rayscene::splitmix;
using rayscene::sub;
using rayscene::uniform01;

// ---------------------------------------------------------------- 配置补全
struct Resolved {
    Platform platform{Platform::Airborne};
    double divergenceRad{0.5e-3};
    double sigmaTheta{0.125e-3};    // 高斯光束角分布 1σ（= 1/e² 全角 / 4）
    double pulseSigmaM{0.25};       // 脉冲在距离域的 1σ（m）
    double binM{0.075};             // 波形距离采样（m）
    int samples{16};
    int maxReturns{5};
    double threshold{0.02};
    double referenceRange{60.0};
    double maxRange{500.0};
    double rangeNoise{0.02};
    double atmosphere2{1.0};        // 双程大气透过率
    bool leafTransmission{true};
    int maxInteractions{32};
    bool waveform{false};
};

// ---------------------------------------------------------------- 场景
// 三角网格场景模型：几何（BVH、法向、地面高程）由共用的 rayscene::Scene 提供，逐网格加激光光学属性。
class MeshSceneModel final : public SceneModel {
public:
    // 将三角网格、地面几何和激光光学表装配为脉冲追踪场景。
    explicit MeshSceneModel(SceneInput& input)
    {
        if (input.optics.size() != input.meshes.size()) input.optics.resize(input.meshes.size());
        rayscene::Input geometry;
        geometry.sizeNorth = input.sizeNorth;
        geometry.sizeEast = input.sizeEast;
        geometry.ground.reserve(input.optics.size());
        for (const auto& optics : input.optics) geometry.ground.push_back(optics.ground ? 1 : 0);
        geometry.meshes = std::move(input.meshes);
        geometry.instances = std::move(input.instances);
        m_geo = std::make_unique<rayscene::Scene>(std::move(geometry), "LiDAR");
        m_optics = std::move(input.optics);
    }
    // 从共享网格场景取得航线规划所需的北向范围。
    double sizeNorth() const override { return m_geo->sizeNorth(); }
    // 读取场景东向跨度，供扫描带投影使用。
    double sizeEast() const override { return m_geo->sizeEast(); }
    // 查询是否存在可用于测高的地面加速结构。
    bool hasGround() const override { return m_geo->hasGround(); }
    // 用场景中心地面高程作为扫描平台的高度基准。
    double centreGround() const override { return m_geo->centreGround(); }
    // 查询指定平面位置的地面高程，未命中时采用传入的备用值。
    double groundHeight(double north, double east, double fallback) const override { return m_geo->groundHeight(north, east, fallback); }

    // 逐次命中：贡献 weight·T²·ρ·|cosθ|；植被叶片按透射率继续（leafTransmission），透明介质穿过。
    void traceSubRay(const Vector3& origin, const Vector3& dir, double weight, double maxRange, bool leafTransmission,
                     int maxInteractions, std::vector<SubRayReturn>& out) const override
    {
        double energy = 1.0;  // 单程透过（叶片透射累计）
        Ray ray{origin, dir, kRayEpsilon, maxRange};
        for (int k = 0; k < maxInteractions; ++k) {
            const auto hit = m_geo->closestHit(ray);
            if (!hit || !(hit->distance <= maxRange)) return;
            const MeshOptics& optics = m_optics[m_geo->meshOf(*hit)];
            ray.minimum = hit->distance + kRayEpsilon;
            if (optics.kind == kTransparent) continue;
            const double cosine = std::abs(dot(m_geo->normal(*hit), dir));
            const double value = weight * energy * energy * std::clamp(optics.reflectance, 0.0, 1.0) * cosine;
            out.push_back({hit->distance, value, optics.kind, optics.ground});
            const double tau = std::clamp(optics.transmittance, 0.0, 1.0);
            if (!leafTransmission || !(tau > 0.0)) return;
            energy *= tau;
            if (energy < 1.0e-4) return;
        }
    }

private:
    std::unique_ptr<rayscene::Scene> m_geo;
    std::vector<MeshOptics> m_optics;
};

// 扫描与脉冲处理用的场景视图（几何查询转发给 SceneModel）。
struct SceneData {
    const SceneModel* model{nullptr};
    double sizeNorth{100.0}, sizeEast{100.0};
    double centreGround{0.0};

    // 绑定几何接口并缓存扫描规划所需的场景范围。
    explicit SceneData(const SceneModel& m)
        : model(&m), sizeNorth(std::max(0.01, m.sizeNorth())), sizeEast(std::max(0.01, m.sizeEast())), centreGround(m.centreGround()) {}
    // 委托场景将北、东、高坐标转换为世界坐标。
    Vector3 world(double north, double east, double up) const { return model->world(north, east, up); }
    // 把世界坐标转换回工程北向位置。
    double north(const Vector3& w) const { return model->north(w); }
    // 把世界坐标转换回工程东向位置。
    double east(const Vector3& w) const { return model->east(w); }
    // 通过场景接口按位置查地面高程，避免扫描代码依赖具体几何实现。
    double groundHeight(double north, double east, double fallback) const { return model->groundHeight(north, east, fallback); }
};

// ---------------------------------------------------------------- 扫描几何
struct PulseGeometry {
    Vector3 origin{};
    Vector3 dir{};
    double time{0.0};
    double scanAngleDeg{0.0};
    std::uint16_t source{1};
    std::uint8_t scanDirection{1};
    std::uint8_t edge{0};
};

struct Segment {
    long long first{0};
    long long count{0};
    std::uint16_t source{1};
    double startTime{0.0};
    // 机载：航线起点（北、东）、单位航向、长度、绝对航高（世界 y）、有效脉冲频率
    double n0{0}, e0{0}, hn{1}, he{0}, length{0}, altitude{0}, prf{1};
    // 地基：站点世界坐标、方位/高度角起点与步长、高度角个数
    Vector3 station{};
    double az0{0}, azStep{1}, el0{0}, elStep{1};
    long long nEl{1};
    // 星载：首个光斑沿轨坐标、跨轨坐标、间距
    double along0{0}, across{0}, spacing{1};
    // 记录用
    std::string label;
};

struct Scan {
    Platform platform{Platform::Airborne};
    std::vector<Segment> segments;
    long long total{0};
    // 机载参数
    double speed{8}, scanRate{40}, scanAngle{30 * kDeg};
    ScanPattern pattern{ScanPattern::Oscillating};
    // 星载参数
    double altitude{500000}, offNadir{0}, headingN{1}, headingE{0};
    const SceneData* scene{nullptr};

    // 按全局脉冲编号定位对应的扫描段。
    const Segment& segmentOf(long long index) const
    {
        auto it = std::upper_bound(segments.begin(), segments.end(), index,
                                   [](long long value, const Segment& s) { return value < s.first; });
        return *(it - 1);
    }

    // 将脉冲编号展开为发射位置、方向、时刻和扫描角。
    PulseGeometry pulse(long long index) const
    {
        const Segment& s = segmentOf(index);
        const long long j = index - s.first;
        PulseGeometry p;
        p.source = s.source;
        if (platform == Platform::Airborne) {
            const double t = static_cast<double>(j) / s.prf;
            const double along = std::min(s.length, speed * t);
            const double north = s.n0 + s.hn * along, east = s.e0 + s.he * along;
            p.origin = scene->world(north, east, s.altitude);
            p.time = s.startTime + t;
            const double rn = -s.he, re = s.hn;  // 航向右侧
            const double phase = t * scanRate;
            const double dq = scanRate / s.prf;
            if (pattern == ScanPattern::Conic) {
                const double phi = 2.0 * kPi * (phase - std::floor(phase));
                const double sa = std::sin(scanAngle), ca = std::cos(scanAngle);
                const double fwd = sa * std::cos(phi), right = sa * std::sin(phi);
                p.dir = normalized(neu(s.hn * fwd + rn * right, s.he * fwd + re * right, -ca));
                p.scanAngleDeg = std::atan2(right, ca) / kDeg;
                p.scanDirection = 1;
            } else {
                double theta;
                if (pattern == ScanPattern::Line) {
                    const double q = phase - std::floor(phase);
                    theta = scanAngle * (2.0 * q - 1.0);
                    p.scanDirection = 1;
                    p.edge = (q < dq || q > 1.0 - dq) ? 1 : 0;
                } else {
                    const double q2 = phase - 2.0 * std::floor(0.5 * phase);
                    const bool forward = q2 < 1.0;
                    theta = scanAngle * (forward ? (2.0 * q2 - 1.0) : (3.0 - 2.0 * q2));
                    p.scanDirection = forward ? 1 : 0;
                    const double q = q2 - std::floor(q2);
                    p.edge = (q < dq || q > 1.0 - dq) ? 1 : 0;
                }
                p.dir = normalized(neu(rn * std::sin(theta), re * std::sin(theta), -std::cos(theta)));
                p.scanAngleDeg = theta / kDeg;
            }
        } else if (platform == Platform::Terrestrial) {
            const long long ia = j / s.nEl, ie = j % s.nEl;
            const double az = (s.az0 + s.azStep * static_cast<double>(ia)) * kDeg;
            const double el = (s.el0 + s.elStep * static_cast<double>(ie)) * kDeg;
            p.origin = s.station;
            p.dir = normalized(neu(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)));
            p.time = s.startTime + static_cast<double>(j) * s.prf;  // prf 字段存脉冲间隔（s）
            p.scanAngleDeg = el / kDeg;
            p.scanDirection = 1;
            p.edge = (ie == 0 || ie == s.nEl - 1) ? 1 : 0;
        } else {
            const double along = s.along0 + s.spacing * static_cast<double>(j);
            const double rn = -headingE, re = headingN;
            const double north = 0.5 * scene->sizeNorth + headingN * along + rn * s.across;
            const double east = 0.5 * scene->sizeEast + headingE * along + re * s.across;
            const double ground = scene->groundHeight(north, east, scene->centreGround);
            const Vector3 target = scene->world(north, east, ground);
            p.dir = normalized(neu(rn * std::sin(offNadir), re * std::sin(offNadir), -std::cos(offNadir)));
            const double slant = altitude / std::max(0.05, std::cos(offNadir));
            p.origin = sub(target, mul(p.dir, slant));
            // 2026-12-15：时间按段内光斑序号计（原为 along/7000，along0 为负使 GPS 时间为负，且各轨道都从 0 起而重叠）；
            //   各轨道 startTime 在 buildScan 中顺序累加，整体从 0 起单调递增。星下点地速约 7 km/s。
            p.time = s.startTime + s.spacing * static_cast<double>(j) / 7000.0;
            p.scanAngleDeg = offNadir / kDeg;
            p.scanDirection = 1;
        }
        return p;
    }
};

// 投影场景矩形到 (沿航向, 跨航向)，以场景中心为原点。
void projectExtent(const SceneData& scene, double hn, double he, double& amin, double& amax, double& cmin, double& cmax)
{
    amin = cmin = 1e300;
    amax = cmax = -1e300;
    const double rn = -he, re = hn;
    for (int c = 0; c < 4; ++c) {
        const double dn = ((c & 1) ? 0.5 : -0.5) * scene.sizeNorth;
        const double de = ((c & 2) ? 0.5 : -0.5) * scene.sizeEast;
        const double a = dn * hn + de * he, x = dn * rn + de * re;
        amin = std::min(amin, a); amax = std::max(amax, a);
        cmin = std::min(cmin, x); cmax = std::max(cmax, x);
    }
}

// 按平台配置将航线或站点划分成可逐脉冲访问的扫描段。
Scan buildScan(const Config& cfg, const SceneData& scene, std::vector<std::string>& warnings)
{
    Scan scan;
    scan.platform = cfg.platform;
    scan.scene = &scene;
    // 2026-12-15：LAS 点源 ID 为 uint16，航线/站点/轨道超过 65535 条时原 source++ 回绕到 0；改为夹在 65535 并记一次 warning。
    bool sourceWarned = false;
    const auto nextSource = [&](std::uint16_t& source) {
        const std::uint16_t value = source;
        if (source < 65535) ++source;
        else if (!sourceWarned) {
            sourceWarned = true;
            warnings.push_back("航线/站点/轨道数超过 65535，LAS 点源 ID 从第 65535 条起都记为 65535");
        }
        return value;
    };
    const long long cap = std::max<long long>(1, cfg.maxPulses);
    if (cfg.platform == Platform::Airborne) {
        const auto& a = cfg.airborne;
        scan.speed = std::max(0.1, a.speedMs);
        scan.scanRate = std::max(0.01, a.scanRateHz);
        scan.scanAngle = std::clamp(a.scanAngleDeg, 0.0, 75.0) * kDeg;
        scan.pattern = a.pattern;
        const double altitude = scene.centreGround + std::max(1.0, a.altitudeM);
        double prf = std::max(1.0, a.pulseRateHz);
        std::vector<std::array<double, 4>> lines = a.lines;
        if (lines.empty()) {
            const double hn = std::cos(a.headingDeg * kDeg), he = std::sin(a.headingDeg * kDeg);
            const double rn = -he, re = hn;
            double amin, amax, cmin, cmax;
            projectExtent(scene, hn, he, amin, amax, cmin, cmax);
            const double swath = 2.0 * std::max(1.0, a.altitudeM) * std::tan(std::max(scan.scanAngle, 1.0 * kDeg));
            const double spacing = std::max(0.5, swath * (1.0 - std::clamp(a.overlap, 0.0, 0.9)));
            const long long n = std::max<long long>(1, static_cast<long long>(std::ceil((cmax - cmin) / spacing - 1e-9)));
            // 摆镜/多面镜只在跨轨方向扫描，航线覆盖场景沿轨范围即可；圆锥扫描前后各延伸半个扫描宽度。
            const double lead = a.pattern == ScanPattern::Conic ? 0.5 * swath : 0.0;
            const double cn = 0.5 * scene.sizeNorth, ce = 0.5 * scene.sizeEast;
            for (long long k = 0; k < n; ++k) {
                const double c = 0.5 * (cmin + cmax) + (static_cast<double>(k) - 0.5 * static_cast<double>(n - 1)) * spacing;
                double a0 = amin - lead, a1 = amax + lead;
                if (k % 2 == 1) std::swap(a0, a1);  // 蛇形往返
                lines.push_back({cn + hn * a0 + rn * c, ce + he * a0 + re * c, cn + hn * a1 + rn * c, ce + he * a1 + re * c});
            }
        }
        double totalSeconds = 0.0;
        for (const auto& l : lines) totalSeconds += std::hypot(l[2] - l[0], l[3] - l[1]) / scan.speed;
        if (totalSeconds * prf > static_cast<double>(cap)) {
            const double scaled = static_cast<double>(cap) / totalSeconds;
            std::ostringstream msg;
            msg << "机载脉冲总数 " << static_cast<long long>(totalSeconds * prf) << " 超过上限 maxPulses=" << cap
                << "，脉冲频率由 " << prf << " Hz 降为 " << scaled << " Hz";
            warnings.push_back(msg.str());
            prf = scaled;
        }
        double time = 0.0;
        std::uint16_t source = 1;
        for (const auto& l : lines) {
            Segment s;
            s.n0 = l[0]; s.e0 = l[1];
            s.length = std::hypot(l[2] - l[0], l[3] - l[1]);
            if (!(s.length > 1e-6)) { warnings.push_back("忽略长度为 0 的航线"); continue; }
            s.hn = (l[2] - l[0]) / s.length; s.he = (l[3] - l[1]) / s.length;
            s.altitude = altitude;
            s.prf = prf;
            s.count = static_cast<long long>(std::floor(s.length / scan.speed * prf)) + 1;
            s.first = scan.total;
            s.startTime = time;
            s.source = nextSource(source);
            std::ostringstream label;
            label << std::fixed << std::setprecision(2) << "{\"source\":" << s.source << ",\"startNorth\":" << l[0]
                  << ",\"startEast\":" << l[1] << ",\"endNorth\":" << l[2] << ",\"endEast\":" << l[3]
                  << ",\"altitude\":" << altitude << ",\"pulses\":" << s.count << "}";
            s.label = label.str();
            time += s.length / scan.speed + 10.0;  // 航线间转弯 10 s
            scan.total += s.count;
            scan.segments.push_back(std::move(s));
        }
    } else if (cfg.platform == Platform::Terrestrial) {
        const auto& t = cfg.terrestrial;
        auto stations = t.stations;
        if (stations.empty()) stations.push_back({0.5 * scene.sizeNorth, 0.5 * scene.sizeEast, 1.5});
        const double az0 = t.azimuthStartDeg;
        const double azSpan = std::clamp(t.azimuthEndDeg - t.azimuthStartDeg, 0.0, 360.0);
        const double el0 = std::clamp(std::min(t.elevationMinDeg, t.elevationMaxDeg), -90.0, 90.0);
        const double el1 = std::clamp(std::max(t.elevationMinDeg, t.elevationMaxDeg), -90.0, 90.0);
        double step = std::clamp(t.angularStepDeg, 0.001, 10.0);
        const auto counts = [&](double st, long long& nAz, long long& nEl) {
            nAz = std::max<long long>(1, static_cast<long long>(std::ceil(azSpan / st - 1e-9)));
            nEl = std::max<long long>(1, static_cast<long long>(std::floor((el1 - el0) / st + 1e-9)) + 1);
        };
        long long nAz, nEl;
        counts(step, nAz, nEl);
        const double total = static_cast<double>(nAz) * static_cast<double>(nEl) * static_cast<double>(stations.size());
        if (total > static_cast<double>(cap)) {
            const double old = step;
            step *= std::sqrt(total / static_cast<double>(cap));
            counts(step, nAz, nEl);
            std::ostringstream msg;
            msg << "地基脉冲总数 " << static_cast<long long>(total) << " 超过上限 maxPulses=" << cap << "，角分辨率由 "
                << old << "° 放宽为 " << step << "°";
            warnings.push_back(msg.str());
        }
        double time = 0.0;
        std::uint16_t source = 1;
        const double interval = 1.0 / std::max(1.0, t.pulseRateHz);
        for (const auto& st : stations) {
            Segment s;
            const double ground = scene.groundHeight(st[0], st[1], scene.centreGround);
            s.station = scene.world(st[0], st[1], ground + st[2]);
            s.az0 = az0; s.azStep = azSpan / static_cast<double>(nAz);
            s.el0 = el0; s.elStep = nEl > 1 ? (el1 - el0) / static_cast<double>(nEl - 1) : 0.0;
            s.nEl = nEl;
            s.prf = interval;
            s.count = nAz * nEl;
            s.first = scan.total;
            s.startTime = time;
            s.source = nextSource(source);
            std::ostringstream label;
            label << std::fixed << std::setprecision(3) << "{\"source\":" << s.source << ",\"north\":" << st[0]
                  << ",\"east\":" << st[1] << ",\"heightAboveGround\":" << st[2] << ",\"height\":" << (ground + st[2])
                  << ",\"azimuthSteps\":" << nAz << ",\"elevationSteps\":" << nEl << ",\"angularStepDeg\":" << step << "}";
            s.label = label.str();
            time += static_cast<double>(s.count) * interval + 60.0;
            scan.total += s.count;
            scan.segments.push_back(std::move(s));
        }
    } else {
        const auto& sp = cfg.spaceborne;
        scan.altitude = std::max(1000.0, sp.altitudeM);
        scan.offNadir = std::clamp(sp.offNadirDeg, -30.0, 30.0) * kDeg;
        scan.headingN = std::cos(sp.headingDeg * kDeg);
        scan.headingE = std::sin(sp.headingDeg * kDeg);
        double amin, amax, cmin, cmax;
        projectExtent(scene, scan.headingN, scan.headingE, amin, amax, cmin, cmax);
        double along = std::max(1.0, sp.alongTrackSpacingM), across = std::max(1.0, sp.crossTrackSpacingM);
        // 光斑中心落在场景内：n = ⌊范围/间距⌋，网格以场景中心对称（100 m / 20 m → 10、30、50、70、90 m）。
        const auto gridCount = [](double lo, double hi, double spacing) {
            return std::max<long long>(1, static_cast<long long>(std::floor((hi - lo) / spacing + 1e-9)));
        };
        long long nAlong = gridCount(amin, amax, along), nAcross = gridCount(cmin, cmax, across);
        if (static_cast<double>(nAlong) * static_cast<double>(nAcross) > static_cast<double>(cap)) {
            const double f = std::sqrt(static_cast<double>(nAlong) * static_cast<double>(nAcross) / static_cast<double>(cap));
            along *= f; across *= f;
            nAlong = gridCount(amin, amax, along); nAcross = gridCount(cmin, cmax, across);
            warnings.push_back("星载光斑数超过 maxPulses，沿轨/跨轨间距已按比例放大");
        }
        std::uint16_t source = 1;
        double time = 0.0;  // 2026-12-15：各轨道按顺序累加时间（原 startTime 恒为 0，各轨道 GPS 时间重叠）
        for (long long k = 0; k < nAcross; ++k) {
            Segment s;
            s.across = 0.5 * (cmin + cmax) + (static_cast<double>(k) - 0.5 * static_cast<double>(nAcross - 1)) * across;
            s.along0 = 0.5 * (amin + amax) - 0.5 * static_cast<double>(nAlong - 1) * along;
            s.spacing = along;
            s.count = nAlong;
            s.first = scan.total;
            s.startTime = time;
            s.source = nextSource(source);
            time += static_cast<double>(nAlong) * along / 7000.0;  // 与 Scan::pulse 同一地速（约 7 km/s）
            std::ostringstream label;
            label << std::fixed << std::setprecision(2) << "{\"source\":" << s.source << ",\"acrossTrack\":" << s.across
                  << ",\"footprints\":" << nAlong << ",\"alongTrackSpacing\":" << along << "}";
            s.label = label.str();
            scan.total += s.count;
            scan.segments.push_back(std::move(s));
        }
    }
    if (scan.total <= 0 || scan.segments.empty()) throw std::runtime_error("LiDAR: scan produced no pulses");
    return scan;
}

// ---------------------------------------------------------------- 单个脉冲
struct Contribution {
    double range;
    double amplitude;  // 已含 T_atm² 与 (R_ref/R)²
    int kind;
    bool ground;
};

struct FootprintRow {
    long long shot;
    double east, north, groundZ;
    std::array<double, 6> rh;  // RH25/50/75/95/98/100
    int peaks;
};

struct ChunkOutput {
    std::vector<pointcloud::LasPoint> points;
    std::vector<char> waveforms;
    std::vector<FootprintRow> footprints;
    long long shotsWithReturn{0};
    long long dropped{0};
    long long waveformShots{0};
};

class PulseTracer {
public:
    // 绑定当前扫描任务的配置、场景和预计算参数。
    PulseTracer(const Config& cfg, const Resolved& r, const SceneData& scene, const Scan& scan)
        : m_cfg(cfg), m_r(r), m_scene(scene), m_scan(scan) {}

    // 处理单个脉冲，将检测到的回波和波形记录写入当前任务块。
    void process(long long index, ChunkOutput& out)
    {
        const PulseGeometry pg = m_scan.pulse(index);
        if (!std::isfinite(pg.origin[0]) || !std::isfinite(pg.origin[1]) || !std::isfinite(pg.origin[2]) ||
            !std::isfinite(pg.dir[0])) { ++out.dropped; return; }
        std::uint64_t rng = splitmix(static_cast<std::uint64_t>(m_cfg.seed) * 0x2545f4914f6cdd1dULL ^ static_cast<std::uint64_t>(index));
        m_hits.clear();
        // 光斑子射线：Vogel 螺旋（径向按高斯分位数），等权。
        const int n = m_r.samples;
        const Vector3 helper = std::abs(pg.dir[1]) < 0.9 ? Vector3{0.0, 1.0, 0.0} : Vector3{1.0, 0.0, 0.0};
        const Vector3 u = normalized(cross(pg.dir, helper));
        const Vector3 v = cross(pg.dir, u);
        const double rotation = 2.0 * kPi * uniform01(rng);
        const double weight = 1.0 / static_cast<double>(n);
        for (int i = 0; i < n; ++i) {
            Vector3 d = pg.dir;
            if (n > 1 && m_r.sigmaTheta > 0.0) {
                const double q = (static_cast<double>(i) + 0.5) / static_cast<double>(n);
                const double alpha = m_r.sigmaTheta * std::sqrt(-2.0 * std::log(1.0 - q));
                const double phi = rotation + kGoldenAngle * static_cast<double>(i);
                const double t = std::tan(alpha);
                d = normalized(add(pg.dir, add(mul(u, t * std::cos(phi)), mul(v, t * std::sin(phi)))));
            }
            traceSubRay(pg.origin, d, weight);
        }
        if (m_hits.empty()) return;
        // 全波形（距离域）。
        double rmin = 1e300, rmax = -1e300;
        for (const auto& h : m_hits) { rmin = std::min(rmin, h.range); rmax = std::max(rmax, h.range); }
        const double pad = 4.0 * m_r.pulseSigmaM;
        double bin = m_r.binM;
        double start = rmin - pad;
        std::size_t bins = static_cast<std::size_t>(std::ceil((rmax - rmin + 2.0 * pad) / bin)) + 1;
        if (bins > kMaxWaveformBins) {
            bin = (rmax - rmin + 2.0 * pad) / static_cast<double>(kMaxWaveformBins - 1);
            bins = kMaxWaveformBins;
        }
        m_wave.assign(bins, 0.0);
        const double inv2s2 = 1.0 / (2.0 * m_r.pulseSigmaM * m_r.pulseSigmaM);
        for (const auto& h : m_hits) {
            const double c = (h.range - start) / bin;
            const long long lo = std::max<long long>(0, static_cast<long long>(std::floor(c - pad / bin)));
            const long long hi = std::min<long long>(static_cast<long long>(bins) - 1, static_cast<long long>(std::ceil(c + pad / bin)));
            for (long long b = lo; b <= hi; ++b) {
                const double dr = start + static_cast<double>(b) * bin - h.range;
                m_wave[static_cast<std::size_t>(b)] += h.amplitude * std::exp(-dr * dr * inv2s2);
            }
        }
        // 离散回波：超过阈值的局部峰（抛物线细化），按时间顺序取前 maxReturns 个。
        m_peaks.clear();
        for (std::size_t b = 1; b + 1 < bins; ++b) {
            const double y1 = m_wave[b];
            if (y1 < m_r.threshold || !(y1 > m_wave[b - 1]) || y1 < m_wave[b + 1]) continue;
            const double y0 = m_wave[b - 1], y2 = m_wave[b + 1];
            const double denom = y0 - 2.0 * y1 + y2;
            double off = denom < 0.0 ? 0.5 * (y0 - y2) / denom : 0.0;
            off = std::clamp(off, -0.5, 0.5);
            m_peaks.push_back({start + (static_cast<double>(b) + off) * bin, y1 - 0.25 * (y0 - y2) * off});
        }
        const bool writeWave = m_r.waveform;
        if (m_peaks.empty() && !writeWave) return;
        const std::size_t returns = std::min<std::size_t>(m_peaks.size(), static_cast<std::size_t>(m_r.maxReturns));
        if (returns > 0) ++out.shotsWithReturn;
        for (std::size_t k = 0; k < returns; ++k) {
            const auto& peak = m_peaks[k];
            // 峰的主导表面：在峰位置贡献最大的命中。
            const Contribution* best = nullptr;
            double bestValue = -1.0;
            for (const auto& h : m_hits) {
                const double dr = peak.range - h.range;
                const double value = h.amplitude * std::exp(-dr * dr * inv2s2);
                if (value > bestValue) { bestValue = value; best = &h; }
            }
            const double range = peak.range + (m_r.rangeNoise > 0.0 ? m_r.rangeNoise * gaussian(rng) : 0.0);
            const Vector3 p = add(pg.origin, mul(pg.dir, range));
            const double north = m_scene.north(p), east = m_scene.east(p);
            const double hag = p[1] - m_scene.groundHeight(north, east, m_scene.centreGround);
            pointcloud::LasPoint rec{};
            rec.x = east + m_cfg.originEast; rec.y = north + m_cfg.originNorth; rec.z = p[1] + m_cfg.originHeight;
            rec.gpsTime = pg.time;
            // 强度 = 距离与大气归一化后的表观反射率（峰值 ×(R/R_ref)²/T²，0–1 → 0–65535），便于跨距离比较材质；
            // 探测仍用未归一化的回波振幅。
            const double rangeNorm = (std::max(peak.range, 0.1) / m_r.referenceRange) * (std::max(peak.range, 0.1) / m_r.referenceRange);
            const double apparent = m_r.atmosphere2 > 0.0 ? peak.amplitude * rangeNorm / m_r.atmosphere2 : 0.0;
            rec.intensity = static_cast<std::uint16_t>(std::lround(std::clamp(apparent, 0.0, 1.0) * 65535.0));
            rec.returnNumber = static_cast<std::uint8_t>(k + 1);
            rec.returnCount = static_cast<std::uint8_t>(returns);
            rec.scanDirection = pg.scanDirection;
            rec.edge = pg.edge;
            const int kind = best ? best->kind : kOther;
            rec.classification = pointcloud::asprsClass(kind, best && best->ground, hag);
            rec.scanAngleRank = static_cast<std::int8_t>(std::clamp(std::lround(pg.scanAngleDeg), -90L, 90L));
            rec.userData = static_cast<std::uint8_t>(kind >= 0 ? kind : 255);
            rec.source = pg.source;
            if (!std::isfinite(rec.x) || !std::isfinite(rec.y) || !std::isfinite(rec.z)) continue;
            out.points.push_back(rec);
        }
        if (writeWave) {
            ++out.waveformShots;
            const Vector3 o = pg.origin;
            appendBytes(out.waveforms, static_cast<std::uint64_t>(index));
            appendBytes(out.waveforms, static_cast<std::uint16_t>(pg.source));
            appendBytes(out.waveforms, static_cast<std::uint16_t>(returns));
            appendBytes(out.waveforms, static_cast<std::uint32_t>(bins));
            appendBytes(out.waveforms, pg.time);
            for (double value : {m_scene.east(o) + m_cfg.originEast, m_scene.north(o) + m_cfg.originNorth, o[1] + m_cfg.originHeight})
                appendBytes(out.waveforms, value);
            for (double value : {pg.dir[2], pg.dir[0], pg.dir[1]}) appendBytes(out.waveforms, static_cast<float>(value));
            appendBytes(out.waveforms, start);
            appendBytes(out.waveforms, static_cast<float>(bin));
            for (double value : m_wave) appendBytes(out.waveforms, static_cast<float>(value));
            if (m_cfg.platform == Platform::Spaceborne && !m_peaks.empty()) footprint(index, pg, start, bin, out);
        }
    }

private:
    // 委托场景模型追踪一条光斑子射线并累计沿途贡献。
    void traceSubRay(const Vector3& origin, const Vector3& dir, double weight)
    {
        m_returns.clear();
        m_scene.model->traceSubRay(origin, dir, weight, m_r.maxRange, m_r.leafTransmission, m_r.maxInteractions, m_returns);
        for (const auto& ret : m_returns) {
            const double range = ret.range;
            if (!(range <= m_r.maxRange)) continue;
            const double rangeFactor = (m_r.referenceRange / std::max(range, 0.1)) * (m_r.referenceRange / std::max(range, 0.1));
            const double value = ret.value * m_r.atmosphere2 * rangeFactor;
            if (std::isfinite(value) && value > 0.0) m_hits.push_back({range, value, ret.kind, ret.ground});
        }
    }

    // 星载光斑高度指标：地面取最后一个峰（最远），RH_n（n = 25/50/75/95/98）= 从波形远端累计能量达到 n% 处
    // 相对地面峰的高度；RH100 = 信号起点（见下）的高度。
    void footprint(long long index, const PulseGeometry& pg, double start, double bin, ChunkOutput& out) const
    {
        const double groundRange = m_peaks.back().range;
        double total = 0.0;
        for (double v : m_wave) total += v;
        if (!(total > 0.0)) return;
        const double vertical = std::abs(pg.dir[1]);
        FootprintRow row{};
        row.shot = index;
        const Vector3 g = add(pg.origin, mul(pg.dir, groundRange));
        row.east = m_scene.east(g) + m_cfg.originEast;
        row.north = m_scene.north(g) + m_cfg.originNorth;
        row.groundZ = g[1] + m_cfg.originHeight;
        row.peaks = static_cast<int>(m_peaks.size());
        const std::array<double, 5> levels{0.25, 0.50, 0.75, 0.95, 0.98};
        std::size_t level = 0;
        double cumulative = 0.0;
        for (std::size_t b = m_wave.size(); b-- > 0 && level < levels.size();) {
            cumulative += m_wave[b];
            while (level < levels.size() && cumulative >= levels[level] * total * (1.0 - 1e-12)) {
                const double range = start + static_cast<double>(b) * bin;
                row.rh[level] = (groundRange - range) * vertical;
                ++level;
            }
        }
        // RH100 = 信号起点：波形首次达到 min(探测阈值, 1% 波形峰值) 处的高度，且不低于 RH98。
        double peakValue = 0.0;
        for (double v : m_wave) peakValue = std::max(peakValue, v);
        const double startLevel = std::min(m_r.threshold, 0.01 * peakValue);
        row.rh[5] = row.rh[4];
        for (std::size_t b = 0; b < m_wave.size(); ++b)
            if (m_wave[b] >= startLevel) {
                row.rh[5] = std::max(row.rh[4], (groundRange - (start + static_cast<double>(b) * bin)) * vertical);
                break;
            }
        out.footprints.push_back(row);
    }

    const Config& m_cfg;
    const Resolved& m_r;
    const SceneData& m_scene;
    const Scan& m_scan;
    std::vector<Contribution> m_hits;
    std::vector<SubRayReturn> m_returns;
    std::vector<double> m_wave;
    struct PeakRec { double range, amplitude; };
    std::vector<PeakRec> m_peaks;
};

// 结合平台类型确定发散角、脉宽、采样数和量程等缺省参数。
Resolved resolve(const Config& cfg, std::vector<std::string>& warnings)
{
    Resolved r;
    r.platform = cfg.platform;
    const bool air = cfg.platform == Platform::Airborne, tls = cfg.platform == Platform::Terrestrial;
    double divergenceMrad = cfg.beamDivergenceMrad;
    if (cfg.platform == Platform::Spaceborne) {
        const double derived = std::max(0.1, cfg.spaceborne.footprintDiameterM) / std::max(1000.0, cfg.spaceborne.altitudeM) * 1000.0;
        if (divergenceMrad > 0.0 && std::abs(divergenceMrad - derived) > 1e-9)
            warnings.push_back("星载光束发散角由 footprintDiameterM / altitudeM 换算，忽略 beamDivergenceMrad");
        divergenceMrad = derived;
    } else if (!(divergenceMrad > 0.0)) {
        divergenceMrad = tls ? 0.35 : 0.5;
    }
    r.divergenceRad = std::clamp(divergenceMrad, 0.0, 100.0) * 1.0e-3;
    r.sigmaTheta = 0.25 * r.divergenceRad;
    const double fwhm = cfg.pulseWidthNs > 0.0 ? std::clamp(cfg.pulseWidthNs, 0.1, 100.0) : (air || tls ? 4.0 : 14.0);
    r.pulseSigmaM = 0.5 * kLightSpeed * fwhm * 1.0e-9 * kFwhmToSigma;
    r.binM = 0.5 * kLightSpeed * std::clamp(cfg.binNs, 0.05, 20.0) * 1.0e-9;
    r.samples = cfg.footprintSamples > 0 ? std::clamp(cfg.footprintSamples, 1, 4096) : (air ? 16 : (tls ? 4 : 400));
    r.maxReturns = std::clamp(cfg.maxReturns, 1, 7);
    r.threshold = cfg.detectionThreshold > 0.0 ? std::clamp(cfg.detectionThreshold, 1.0e-6, 10.0)
                                               : (cfg.platform == Platform::Spaceborne ? 0.005 : 0.02);
    if (cfg.referenceRangeM > 0.0) r.referenceRange = cfg.referenceRangeM;
    else if (air) r.referenceRange = std::max(1.0, cfg.airborne.altitudeM);
    else if (tls) r.referenceRange = 100.0;
    else r.referenceRange = std::max(1000.0, cfg.spaceborne.altitudeM);
    if (cfg.maxRangeM > 0.0) r.maxRange = cfg.maxRangeM;
    else if (air) r.maxRange = std::max(1.0, cfg.airborne.altitudeM) / std::cos(std::clamp(cfg.airborne.scanAngleDeg, 0.0, 75.0) * kDeg) * 2.0 + 200.0;
    else if (tls) r.maxRange = 300.0;
    else r.maxRange = std::max(1000.0, cfg.spaceborne.altitudeM) / std::max(0.05, std::cos(std::clamp(cfg.spaceborne.offNadirDeg, -30.0, 30.0) * kDeg)) + 5000.0;
    r.rangeNoise = std::clamp(cfg.rangeNoiseM, 0.0, 10.0);
    const double t = std::clamp(cfg.atmosphereTransmittance, 0.0, 1.0);
    r.atmosphere2 = t * t;
    r.leafTransmission = cfg.leafTransmission;
    r.maxInteractions = std::clamp(cfg.maxInteractions, 1, 1024);
    r.waveform = cfg.waveform < 0 ? cfg.platform == Platform::Spaceborne : cfg.waveform != 0;
    return r;
}

}  // namespace

// 将网格输入适配为场景模型后调用共用模拟入口。
Result simulate(const Config& config, SceneInput input, const std::string& outputDirectory, int threads, const Progress& progress)
{
    const MeshSceneModel model(input);
    return simulate(config, model, outputDirectory, threads, progress);
}

// 基于抽象场景完成扫描规划、脉冲计算和产品输出，供面元与体元复用。
Result simulate(const Config& config, const SceneModel& model, const std::string& outputDirectory, int threads, const Progress& progress)
{
    Result result;
    result.warnings = config.warnings;
    const Resolved r = resolve(config, result.warnings);
    const SceneData scene(model);
    if (!model.hasGround()) result.warnings.push_back("场景没有地面：离地高度与平台高度按 0 m 基准");
    const Scan scan = buildScan(config, scene, result.warnings);
    result.pulses = scan.total;

    // 2026-12-15：调用方（fileio_json / facetrtcore / raytracing）传的是 path::string()（Windows 上为本地代码页），
    // 与引擎其余输出同一约定，按窄字符本地代码页构造；原先 u8path 把 GBK 当 UTF-8 解码，中文目录下写到乱码目录。
    const std::filesystem::path directory(outputDirectory);
    std::filesystem::create_directories(directory);
    std::string prefix = config.fileName.empty() ? std::string("lidar") : config.fileName;
    for (char& c : prefix)
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') c = '_';
    const auto lasPath = directory / std::filesystem::u8path(prefix + ".las");
    const auto wavePath = directory / std::filesystem::u8path(prefix + "_waveforms.bin");
    const auto footprintPath = directory / std::filesystem::u8path(prefix + "_footprints.csv");
    const auto summaryPath = directory / std::filesystem::u8path(prefix + "_summary.json");

    pointcloud::LasWriter las(lasPath, {config.originEast, config.originNorth, config.originHeight}, config.epsg,
                              "STREAM Studio LiDAR simulation", "LiDAR");
    std::ofstream waves;
    std::ofstream footprints;
    long long waveformShots = 0;
    if (r.waveform) {
        waves.open(wavePath, std::ios::binary | std::ios::trunc);
        if (!waves) throw std::runtime_error("LiDAR: cannot write " + pathString(wavePath));
        waves.write("STLWF001", 8);
        const std::uint32_t version = 1, reserved = 0;
        const std::uint64_t shots = 0;
        waves.write(reinterpret_cast<const char*>(&version), 4);
        waves.write(reinterpret_cast<const char*>(&reserved), 4);
        waves.write(reinterpret_cast<const char*>(&shots), 8);
        if (config.platform == Platform::Spaceborne) {
            footprints.open(footprintPath, std::ios::trunc);
            if (!footprints) throw std::runtime_error("LiDAR: cannot write " + pathString(footprintPath));
            footprints << "shot,east_m,north_m,ground_z_m,rh25_m,rh50_m,rh75_m,rh95_m,rh98_m,rh100_m,modes\n";
            footprints << std::fixed << std::setprecision(3);
        }
    }

    int workers = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const std::size_t chunkCount = static_cast<std::size_t>((scan.total + static_cast<long long>(kChunkPulses) - 1) / static_cast<long long>(kChunkPulses));
    const std::size_t round = static_cast<std::size_t>(std::max(1, workers)) * 4U;
    std::vector<ChunkOutput> outputs;
    for (std::size_t first = 0; first < chunkCount; first += round) {
        const std::size_t count = std::min(round, chunkCount - first);
        outputs.assign(count, ChunkOutput{});
        cpu::parallelRanges(count, 1, workers, [&](std::size_t begin, std::size_t end) {
            PulseTracer tracer(config, r, scene, scan);
            for (std::size_t c = begin; c < end; ++c) {
                const long long p0 = static_cast<long long>(first + c) * static_cast<long long>(kChunkPulses);
                const long long p1 = std::min(scan.total, p0 + static_cast<long long>(kChunkPulses));
                auto& out = outputs[c];
                for (long long p = p0; p < p1; ++p) {
                    try { tracer.process(p, out); }
                    catch (const std::exception&) { ++out.dropped; }
                }
            }
        });
        for (auto& out : outputs) {
            las.write(out.points);
            result.pulsesWithReturn += out.shotsWithReturn;
            result.droppedPulses += out.dropped;
            if (waves.is_open() && !out.waveforms.empty()) {
                waves.write(out.waveforms.data(), static_cast<std::streamsize>(out.waveforms.size()));
                waveformShots += out.waveformShots;
            }
            if (footprints.is_open())
                for (const auto& row : out.footprints) {
                    footprints << row.shot << ',' << row.east << ',' << row.north << ',' << row.groundZ;
                    for (double v : row.rh) footprints << ',' << v;
                    footprints << ',' << row.peaks << '\n';
                }
        }
        if (progress) progress(static_cast<double>(first + count) / static_cast<double>(chunkCount));
    }
    las.close();
    result.points = las.count();
    result.files.push_back(pathString(lasPath));
    if (waves.is_open()) {
        waves.seekp(16);
        const std::uint64_t shots = static_cast<std::uint64_t>(waveformShots);
        waves.write(reinterpret_cast<const char*>(&shots), 8);
        waves.close();
        if (waves.fail()) throw std::runtime_error("LiDAR: failed writing " + pathString(wavePath));
        result.files.push_back(pathString(wavePath));
    }
    if (footprints.is_open()) {
        footprints.close();
        // 2026-12-15：关闭后检查写入是否成功（磁盘满等）；失败只记 warning、不登记该文件，不中止整次运行。
        if (footprints.fail()) result.warnings.push_back("光斑指标文件写入失败：" + pathString(footprintPath));
        else result.files.push_back(pathString(footprintPath));
    }
    if (result.droppedPulses > 0)
        result.warnings.push_back("有 " + std::to_string(result.droppedPulses) + " 个脉冲因数值异常被丢弃");

    // 摘要 JSON。
    std::ostringstream js;
    js << std::setprecision(10);
    const auto lo = las.minimum(), hi = las.maximum();
    const double area = scene.sizeNorth * scene.sizeEast;
    js << "{\n  \"format\": \"stream-lidar-summary\",\n  \"version\": 1,\n";
    js << "  \"platform\": " << jsonString(platformName(config.platform)) << ",\n";
    if (config.platform == Platform::Airborne) js << "  \"scanPattern\": " << jsonString(scanPatternName(config.airborne.pattern)) << ",\n";
    js << "  \"wavelengthNm\": " << config.wavelengthNm << ",\n";
    js << "  \"beamDivergenceMrad\": " << r.divergenceRad * 1000.0 << ",\n";
    js << "  \"pulseWidthNs\": " << r.pulseSigmaM / (0.5 * kLightSpeed * 1.0e-9 * kFwhmToSigma) << ",\n";
    js << "  \"footprintSamples\": " << r.samples << ",\n";
    js << "  \"maxReturns\": " << r.maxReturns << ",\n";
    js << "  \"detectionThreshold\": " << r.threshold << ",\n";
    js << "  \"referenceRangeM\": " << r.referenceRange << ",\n";
    js << "  \"maxRangeM\": " << r.maxRange << ",\n";
    js << "  \"rangeNoiseM\": " << r.rangeNoise << ",\n";
    js << "  \"binM\": " << r.binM << ",\n";
    js << "  \"atmosphereTransmittanceTwoWay\": " << r.atmosphere2 << ",\n";
    js << "  \"leafTransmission\": " << (r.leafTransmission ? "true" : "false") << ",\n";
    js << "  \"pulses\": " << result.pulses << ",\n";
    js << "  \"pulsesWithReturn\": " << result.pulsesWithReturn << ",\n";
    js << "  \"droppedPulses\": " << result.droppedPulses << ",\n";
    js << "  \"points\": " << result.points << ",\n";
    js << "  \"pointDensityPerM2\": " << (area > 0.0 ? static_cast<double>(result.points) / area : 0.0) << ",\n";
    js << "  \"pointsByReturn\": [";
    for (std::size_t k = 0; k < 5; ++k) js << (k ? ", " : "") << las.byReturn()[k];
    js << "],\n  \"pointsByClass\": {";
    bool firstClass = true;
    for (std::size_t c = 0; c < 256; ++c) {
        if (!las.byClass()[c]) continue;
        js << (firstClass ? "" : ", ") << "\"" << c << "\": " << las.byClass()[c];
        firstClass = false;
    }
    js << "},\n  \"bounds\": {\"minX\": " << lo[0] << ", \"minY\": " << lo[1] << ", \"minZ\": " << lo[2]
       << ", \"maxX\": " << hi[0] << ", \"maxY\": " << hi[1] << ", \"maxZ\": " << hi[2] << "},\n";
    js << "  \"coordinates\": " << jsonString("LAS X=东、Y=北、Z=高（m）= 工程局部坐标（场景西南角为原点，高度同场景）+ lidar.originEast/originNorth/originHeight")
       << ",\n  \"origin\": {\"east\": " << config.originEast << ", \"north\": " << config.originNorth
       << ", \"height\": " << config.originHeight << ", \"epsg\": " << config.epsg << "},\n";
    js << "  \"classification\": " << jsonString("ASPRS：2 地面、3/4/5 低/中/高植被（离地 <0.5 / <2 / ≥2 m）、6 建筑、9 水体、1 其他；user data = 表面类别（0 土壤 1 植被 2 水 3 建筑 4 木质 5 金属 6 其他）；点源 ID = 航线/站点/轨道序号")
       << ",\n";
    js << "  \"intensity\": " << jsonString("表观反射率 ×65535：回波峰值按 (R/R_ref)² 与双程大气透过率归一化（100% 朗伯、法向入射、充满光斑 = 65535）")
       << ",\n";
    js << "  \"segments\": [";
    for (std::size_t k = 0; k < scan.segments.size(); ++k) js << (k ? ",\n    " : "\n    ") << scan.segments[k].label;
    js << "\n  ],\n  \"files\": [";
    for (std::size_t k = 0; k < result.files.size(); ++k) js << (k ? ", " : "") << jsonString(result.files[k]);
    js << "],\n";
    if (r.waveform)
        js << "  \"waveformLayout\": " << jsonString(
            "小端；文件头 8 字节 \"STLWF001\" + uint32 版本 + uint32 保留 + uint64 记录数；每条记录：uint64 脉冲序号、uint16 点源 ID、"
            "uint16 离散回波数、uint32 采样数 n、double GPS 时间、double 发射点 东/北/高、float 光轴方向 东/北/上、"
            "double 首个采样的距离（m）、float 距离采样间隔（m）、float[n] 波形振幅（以参考距离处法向 100% 朗伯充满光斑的峰值为 1）") << ",\n";
    js << "  \"warnings\": [";
    for (std::size_t k = 0; k < result.warnings.size(); ++k) js << (k ? ", " : "") << jsonString(result.warnings[k]);
    js << "]\n}\n";
    std::ofstream summary(summaryPath, std::ios::trunc | std::ios::binary);
    if (!summary) throw std::runtime_error("LiDAR: cannot write " + pathString(summaryPath));
    const std::string text = js.str();
    summary.write(text.data(), static_cast<std::streamsize>(text.size()));
    summary.close();
    result.files.push_back(pathString(summaryPath));
    return result;
}

}  // namespace histream::lidar
