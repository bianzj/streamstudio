// ==========================================================================
// 文件：mmwave_radar.cpp
// 功能：三维主动毫米波雷达（FMCW 成像雷达）点云模拟实现，接口见 mmwave_radar.h，配置见 mmwave_config.h。
// 流程（每帧）：
//   1. 位姿：沿路径按帧率取传感器位置（离地高度随地面高程）、视轴方位（行进方向 + 安装偏置）与俯仰、平台速度；
//   2. 射线：在 ±方位/±俯仰视场内按 raySpacing 分层随机抖动布射线（逐帧可复现），每条射线代表立体角 dΩ = Δα·Δε·cosε；
//      穿过植被叶片按 Water Cloud 计体散射并双程衰减，命中不透明面按局地入射角取表面 σ⁰（复用三维主动微波算子，
//      极化基旋转后取 VV/VH/HH 之一），RCS 贡献 σ = σ⁰·R²dΩ/cosθ（叶片为 τ²(1−e^{−2Bm/μ})·A·R²dΩ）；
//      可选镜面二次反射：回到雷达方向时按二面角权重计入，距离取半程长度（落在两面交线）；
//   3. 雷达方程：S = g(α,ε)²·σ·T/R⁴，P = C·S，C = P_t·G²·λ²/((4π)³L)；g 为单程高斯方向图（半功率半宽），
//      T = exp(−κ·路径长)（κ：氧气 + 水汽 + 雾液水 Rayleigh 吸收，水平路径，与三维微波大气同一组算子）；
//   4. 成像：斜入射面元的距离向脚印 R·Δθ·tanθ 拆成多个随机相位散射点（地面杂波连续）；按分辨率（ΔR = c/2B、Δα、Δε）
//      把贡献以高斯点扩散（功率半高宽 = 1 个分辨单元）溅射到数据立方体，
//      相干模式下按独立随机相位复数叠加（形成相干斑与目标闪烁）；加热噪声 N = kT₀F/T_int（复高斯）；
//      2026-12-15：每条射线的功率按非相干立体角口径分配（一条射线代表一块面积上的随机散射体集合，S_i ∝ dΩ），
//      故相干叠加的相位取按（帧、射线、贡献序号、片段）哈希的可复现随机相位，而非确定性几何相位 4πR/λ；
//      这样相干求和的期望功率 = Σ S_i，与射线密度无关（原几何相位在同一分辨单元内同相叠加 ≈ M·S_tot，随 1/raySpacing² 发散）。
//      距离、方位、俯仰与径向速度仍按几何计算，不受影响；
//   5. 检测：沿距离向 CA-CFAR（保护/训练单元，α = N_tr(P_fa^{−1/N_tr} − 1)）+ 绝对 SNR 门限 + 3×3×3 局部极大，
//      抛物线细化距离/方位/俯仰；RCS 由雷达方程反算（扣除噪声），径向速度 = −v_平台·视线方向（场景静止）。
// 不含：多普勒维分辨（速度只作属性）、旁瓣与栅瓣、多发多收通道误差、降雨与烟尘衰减、三次及以上多径、动目标。
// 约定：坐标与 LiDAR 相同（rayscene 世界坐标；输出 X 东 Y 北 Z 高 + origin*）；表面类别编码同 mw3d::SurfaceKind。
// ==========================================================================

#include "mmwave_radar.h"

#include "pointcloud_io.h"
#include "../compute/cpu_executor.h"
#include "../imaging/physics/microwave_atmosphere.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace histream::mmwave {
namespace {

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
using raytracing::Ray;
using raytracing::Vector3;

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr double kLightSpeed = 299792458.0;
constexpr double kBoltzmann = 1.380649e-23;
constexpr double kT0 = 290.0;
constexpr double kRayEpsilon = 1.0e-4;
constexpr double kPsfSigma = 0.6005612043932249;  // 振幅核 σ（单元）：功率核 exp(−d²/σ²) 半高宽 = 1 个单元
constexpr int kPsfRadius = 2;
constexpr std::size_t kMaxCubeCells = 40000000;   // 约 320 MB（complex<float>）
constexpr long long kMaxRaysPerFrame = 4000000;

// 将分贝形式的功率比还原到线性尺度。
double dbToLinear(double db) { return std::pow(10.0, db / 10.0); }
// 对线性功率设正下限，再用十进制对数换算分贝。
double linearToDb(double v) { return 10.0 * std::log10(std::max(v, 1.0e-30)); }

// ---------------------------------------------------------------- 补全后的参数
struct Resolved {
    double lambda{0.0039};
    double rangeRes{0.15};
    double fovAz{60 * kDeg}, fovEl{15 * kDeg};
    double resAz{1.5 * kDeg}, resEl{3 * kDeg};
    double bwAz{60 * kDeg}, bwEl{15 * kDeg};
    double raySpacing{0.1875 * kDeg};
    double maxRange{150.0};
    double radarConstant{1.0};   // C = P_t G² λ² / ((4π)³ L)，W·m²（S 的单位 m⁻²）
    double noiseW{1e-18};        // kT₀F/T_int
    double noiseS{1e-18};        // 噪声在 S 单位下（N / C）
    double kappaNpPerM{0.0};     // 单程比衰减（Np/m）
    double airTemperatureK{294.2};
    double waterVaporGm3{10.0};
    int polIndex{0};             // radarRotateBackscatter 输出 {vv, vh, hh} 的下标
    // 2026-12-15：CA-CFAR 门限系数按训练样本数 n 预计算 α(n) = n(P_fa^{−1/n} − 1)（下标 = n，0..2·训练单元）；
    //   边缘单元训练样本被截断时直接查表，内层循环不再逐单元 std::pow。
    std::vector<double> cfarAlpha;
    int nR{1000}, nA{80}, nE{10};
    double heightM{0.8}, speedMs{10.0}, tiltDeg{0.0};
};

// ---------------------------------------------------------------- 位姿
struct Pose {
    int index{0};
    double time{0.0};
    double north{0.0}, east{0.0}, groundZ{0.0};
    Vector3 origin{};
    Vector3 boresight{}, right{}, up{};
    double azimuthDeg{0.0}, tiltDeg{0.0};
    Vector3 velocity{};
    double speed{0.0};
};

// 沿路径按帧率采样传感器位置、视轴和平台速度。
std::vector<Pose> buildPoses(const Config& cfg, const Resolved& r, const rayscene::ActiveGeometry& scene, std::vector<std::string>& warnings)
{
    const bool station = cfg.platform == Platform::Station;
    auto path = cfg.path;
    const double sx = scene.sizeNorth(), sy = scene.sizeEast();
    if (path.empty()) {
        if (station) path.push_back({0.0, 0.5 * sy});
        else path = {{0.05 * sx, 0.5 * sy}, {0.95 * sx, 0.5 * sy}};
        warnings.push_back(station ? "mmwave.path 为空：固定站放在场景南缘中点，视轴朝北"
                                   : "mmwave.path 为空：沿场景中线自南向北行进");
    }
    std::vector<Pose> poses;
    const auto makePose = [&](double north, double east, double headingDeg, double time, double speed) {
        Pose p;
        p.north = north; p.east = east; p.time = time;
        p.groundZ = scene.groundHeight(north, east, scene.centreGround());
        p.origin = scene.world(north, east, p.groundZ + r.heightM);
        const double az = (std::isfinite(cfg.boresightAzimuthDeg) ? cfg.boresightAzimuthDeg : headingDeg) + cfg.mountAzimuthDeg;
        p.azimuthDeg = std::fmod(std::fmod(az, 360.0) + 360.0, 360.0);
        p.tiltDeg = r.tiltDeg;
        const double A = p.azimuthDeg * kDeg, t = p.tiltDeg * kDeg;
        p.boresight = neu(std::cos(t) * std::cos(A), std::cos(t) * std::sin(A), std::sin(t));
        p.right = neu(-std::sin(A), std::cos(A), 0.0);
        p.up = neu(-std::sin(t) * std::cos(A), -std::sin(t) * std::sin(A), std::cos(t));
        const double h = headingDeg * kDeg;
        p.speed = speed;
        p.velocity = mul(neu(std::cos(h), std::sin(h), 0.0), speed);
        return p;
    };
    if (station || path.size() == 1) {
        for (std::size_t k = 0; k < path.size() && static_cast<int>(poses.size()) < cfg.maxFrames; ++k) {
            Pose p = makePose(path[k][0], path[k][1], 0.0, static_cast<double>(k) / std::max(0.1, cfg.frameRateHz), 0.0);
            p.index = static_cast<int>(poses.size());
            poses.push_back(p);
        }
        if (path.size() > static_cast<std::size_t>(cfg.maxFrames))
            warnings.push_back("固定站位置数超过 maxFrames，只模拟前 " + std::to_string(cfg.maxFrames) + " 个");
        return poses;
    }
    // 折线路径：按 速度/帧率 等距取帧，超过 maxFrames 时放大帧间距。
    std::vector<double> cumulative{0.0};
    for (std::size_t k = 1; k < path.size(); ++k)
        cumulative.push_back(cumulative.back() + std::hypot(path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1]));
    const double total = cumulative.back();
    if (!(total > 1e-6)) {
        Pose p = makePose(path[0][0], path[0][1], 0.0, 0.0, 0.0);
        warnings.push_back("mmwave.path 长度为 0，按单帧静止处理");
        poses.push_back(p);
        return poses;
    }
    double step = r.speedMs / std::max(0.1, cfg.frameRateHz);
    long long count = static_cast<long long>(std::floor(total / step + 1e-9)) + 1;
    if (count > cfg.maxFrames) {
        const double old = step;
        step = cfg.maxFrames > 1 ? total / static_cast<double>(cfg.maxFrames - 1) : total;
        count = cfg.maxFrames;
        std::ostringstream msg;
        msg << "路径共需 " << static_cast<long long>(std::floor(total / old + 1e-9)) + 1 << " 帧，超过 maxFrames=" << cfg.maxFrames
            << "，帧间距由 " << old << " m 放大为 " << step << " m（时间仍按速度换算）";
        warnings.push_back(msg.str());
    }
    std::size_t seg = 1;
    for (long long k = 0; k < count; ++k) {
        const double s = std::min(total, static_cast<double>(k) * step);
        while (seg + 1 < cumulative.size() && cumulative[seg] < s) ++seg;
        const double len = cumulative[seg] - cumulative[seg - 1];
        const double f = len > 0.0 ? (s - cumulative[seg - 1]) / len : 0.0;
        const double dn = path[seg][0] - path[seg - 1][0], de = path[seg][1] - path[seg - 1][1];
        const double heading = std::atan2(de, dn) / kDeg;
        Pose p = makePose(path[seg - 1][0] + f * dn, path[seg - 1][1] + f * de, heading, s / r.speedMs, r.speedMs);
        p.index = static_cast<int>(poses.size());
        poses.push_back(p);
    }
    return poses;
}

// ---------------------------------------------------------------- 射线追踪
struct Contribution {
    double range;     // 单站等效距离（半程长度）
    double alpha;     // 方位（rad，右正）
    double eps;       // 俯仰（rad，上正）
    double power;     // S = g²·σ·T / R⁴
    // 2026-12-15：相干叠加用的随机相位种子（按帧、射线、贡献序号哈希；成像时再按距离片段派生），取代确定性几何相位。
    std::uint64_t phaseKey;
    double spread;    // 射线脚印在距离向的展宽（m）：斜入射的面元覆盖一段距离，成像时沿距离均匀分成多个随机相位散射点
    int kind;
    bool ground;
    bool multipath;   // 二次反射（二面角）贡献
};

// 三角网格散射场景（RayTracing、FacetRT/FacetEB）：叶片三角形逐片穿透（每片沿射线叶面积 1/|cos|，下限 cos 0.15）。
class MeshScatterScene final : public ScatterScene {
public:
    // 将三角网格几何与对应散射属性绑定到雷达场景。
    explicit MeshScatterScene(SceneInput& input)
    {
        if (input.props.size() != input.geometry.meshes.size()) input.props.resize(input.geometry.meshes.size());
        m_ground = input.geometry.ground;
        m_ground.resize(input.geometry.meshes.size(), 0);
        m_props = std::move(input.props);
        m_geo = std::make_unique<rayscene::Scene>(std::move(input.geometry), "mmWave");
    }
    // 读取北向范围，供平台路径定位。
    double sizeNorth() const override { return m_geo->sizeNorth(); }
    // 读取东向范围，供平台路径定位。
    double sizeEast() const override { return m_geo->sizeEast(); }
    // 判断场景是否能提供地面高度参考。
    bool hasGround() const override { return m_geo->hasGround(); }
    // 返回计算离地高度所用的场景中心参考高程。
    double centreGround() const override { return m_geo->centreGround(); }
    // 按平台位置查询地面高程，没有地面时使用备用高度。
    double groundHeight(double north, double east, double fallback) const override { return m_geo->groundHeight(north, east, fallback); }

    // 沿射线累计植被贡献并返回不透明表面的命中信息。
    SurfaceHit walk(const Vector3& origin, const Vector3& dir, double maxRange, int maxLeafHits,
                    const VegetationVisitor& onVegetation) const override
    {
        Ray ray{origin, dir, kRayEpsilon, maxRange};
        for (int step = 0; step < maxLeafHits + 8; ++step) {
            const auto hit = m_geo->closestHit(ray);
            if (!hit) return {};
            const std::size_t mesh = m_geo->meshOf(*hit);
            const int kind = mesh < m_props.size() ? m_props[mesh].kind : 6;
            ray.minimum = hit->distance + kRayEpsilon;
            if (kind < 0) continue;
            Vector3 n = m_geo->normal(*hit);
            if (kind == static_cast<int>(mw3d::SurfaceKind::Vegetation)) {
                if (onVegetation) onVegetation(hit->distance, 1.0 / std::max(std::abs(dot(n, dir)), 0.15), 0.0);
                continue;
            }
            SurfaceHit s;
            s.hit = true;
            s.props = mesh < m_props.size() ? m_props[mesh] : MeshProps{};
            s.ground = mesh < m_ground.size() && m_ground[mesh];
            s.distance = hit->distance;
            s.point = add(origin, mul(dir, hit->distance));
            if (dot(n, dir) > 0.0) n = mul(n, -1.0);  // 朝向入射方一侧
            s.normal = n;
            return s;
        }
        return {};
    }

private:
    std::unique_ptr<rayscene::Scene> m_geo;
    std::vector<MeshProps> m_props;
    std::vector<char> m_ground;
};

class Tracer {
public:
    // 将解析后的雷达参数和散射场景绑定到逐射线计算器。
    Tracer(const Config& cfg, const Resolved& r, const ScatterScene& scene) : m_cfg(cfg), m_r(r), m_scene(scene) {}

    // 按方位和俯仰偏角计算天线单程功率增益。
    double gain(double alpha, double eps) const  // 单程功率方向图
    {
        const double a = alpha / m_r.bwAz, e = eps / m_r.bwEl;
        return std::exp(-std::log(2.0) * (a * a + e * e));
    }

    // rayKey：该射线的可复现随机种子（帧、射线索引），用于派生各贡献的独立随机相位（2026-12-15）。
    void trace(const Pose& pose, double alpha, double eps, double solidAngle, std::uint64_t rayKey, std::vector<Contribution>& out) const
    {
        const Vector3 dir = normalized(add(add(mul(pose.boresight, std::cos(eps) * std::cos(alpha)),
                                               mul(pose.right, std::cos(eps) * std::sin(alpha))),
                                           mul(pose.up, std::sin(eps))));
        const double g = gain(alpha, eps);
        const double g2 = g * g;
        const auto& band = m_cfg.surface.bands.front();
        const bool cross = m_r.polIndex == 1;
        const double aVeg = cross ? band.wcmACross : band.wcmACo;
        const double muEff = std::max(std::abs(dir[1]), 0.05);
        double tau2 = 1.0, cumVwc = 0.0;
        std::uint64_t ordinal = 0;  // 射线内贡献序号（植被段、一次表面、二面角依次编号 = 反射阶/片段区分）
        const auto push = [&](double pathLength, double sigma, int kind, bool ground, double spread, bool multipath) {
            const double range = 0.5 * pathLength;
            ++ordinal;
            if (!(sigma > 0.0) || !std::isfinite(sigma) || !(range > 0.0) || range > m_r.maxRange) return;
            const double t = std::exp(-m_r.kappaNpPerM * pathLength);
            const double r2 = range * range;
            const double s = g2 * sigma * t / (r2 * r2);
            // 2026-12-15：相位种子 = hash(射线种子, 贡献序号, 反射阶)，不再用几何相位 2π·路径长/λ（见文件头第 4 步）。
            const std::uint64_t key = splitmix(rayKey ^ (ordinal * 0x9e3779b97f4a7c15ULL) ^ (multipath ? 0xd6e8feb86659fd93ULL : 0ULL));
            out.push_back({range, alpha, eps, s, key, spread, kind, ground, multipath});
        };
        // 一次散射：植被 Water Cloud 体散射（与三维主动微波同一写法：沿射线叶面积 × vwcPerLai 折算天顶等价 VWC，
        // 按 maxVwc 限幅，双程衰减 exp(−2B·VWC/μ)）+ 第一个不透明面。
        const SurfaceHit surf = m_scene.walk(pose.origin, dir, m_r.maxRange, m_cfg.maxLeafHits,
            [&](double distance, double leafArea, double spread) {
                const double rawNadir = band.vwcPerLai * leafArea * muEff;
                const double used = std::min(rawNadir, std::max(0.0, band.maxVwc - cumVwc));
                if (!(used > 0.0)) return;
                cumVwc += used;
                const double seg = std::exp(-2.0 * band.wcmB * (used / muEff));
                push(2.0 * distance, tau2 * (1.0 - seg) * aVeg * distance * distance * solidAngle,
                     static_cast<int>(mw3d::SurfaceKind::Vegetation), false, spread, false);
                tau2 *= seg;
            });
        if (!surf.hit) return;
        const MeshProps& props = surf.props;
        const bool isGround = surf.ground;
        const Vector3 view = mul(dir, -1.0);
        const double cosInc = std::clamp(dot(surf.normal, view), 0.0, 1.0);
        const double localInc = std::acos(cosInc) / kDeg;
        const auto kind = static_cast<mw3d::SurfaceKind>(std::clamp(props.kind, 0, 6));
        const auto sigma0 = mw3d::evaluateOpaqueRadarSurface(kind, band, m_cfg.surface, localInc, props.temperatureK, props.soilMoisture);
        const std::array<double, 3> viewArr{view[0], view[1], view[2]};
        const std::array<double, 3> normArr{surf.normal[0], surf.normal[1], surf.normal[2]};
        const double area = surf.distance * surf.distance * solidAngle / std::max(cosInc, 0.05);
        if (sigma0.ok) {
            const auto global = stream::radarRotateBackscatter(sigma0.vv, sigma0.vh, sigma0.hh, viewArr, normArr);
            // 斜入射面元在距离向的脚印：R·Δθ·tanθ（tanθ 上限 20，展宽不超过 R/2）。
            const double sinInc = std::sqrt(std::max(0.0, 1.0 - cosInc * cosInc));
            const double spread = std::min(surf.distance * m_r.raySpacing * std::min(sinInc / std::max(cosInc, 1e-6), 20.0), 0.5 * surf.distance);
            push(2.0 * surf.distance, tau2 * global[static_cast<std::size_t>(m_r.polIndex)] * area, props.kind, isGround, spread, false);
        }
        // 二次反射（二面角）：镜面方向追二次射线，第二面再反射回雷达方向时计入，距离 = 半程长度。
        if (!m_cfg.multipath || !(m_cfg.surface.dihedralGain > 0.0)) return;
        const Vector3 refl = normalized(sub(dir, mul(surf.normal, 2.0 * dot(dir, surf.normal))));
        double tau2s = 1.0, cumVwc2 = 0.0;
        const double muEff2 = std::max(std::abs(refl[1]), 0.05);
        const SurfaceHit surf2 = m_scene.walk(add(surf.point, mul(surf.normal, 1.0e-3)), refl, m_r.maxRange, m_cfg.maxLeafHits,
            [&](double, double leafArea, double) {
                const double rawNadir = band.vwcPerLai * leafArea * muEff2;
                const double used = std::min(rawNadir, std::max(0.0, band.maxVwc - cumVwc2));
                if (!(used > 0.0)) return;
                cumVwc2 += used;
                tau2s *= std::exp(-2.0 * band.wcmB * (used / muEff2));
            });
        if (!surf2.hit) return;
        const Vector3 refl2 = normalized(sub(refl, mul(surf2.normal, 2.0 * dot(refl, surf2.normal))));
        const double weight = mw3d::radarDihedralWeight(dot(refl2, view), m_cfg.surface);
        if (!(weight > 0.0)) return;
        const MeshProps& props2 = surf2.props;
        const auto kind2 = static_cast<mw3d::SurfaceKind>(std::clamp(props2.kind, 0, 6));
        // 2026-12-15：回程 surf2 → 雷达做遮挡检查（原先未查，被墙/车体挡住的多径也计入），被挡则丢弃该多径贡献；
        //   回程穿过植被按与去程同一 Water Cloud 口径（沿射线叶面积 × vwcPerLai，maxVwc 限幅）计单程衰减。
        const Vector3 toRadar = sub(pose.origin, surf2.point);
        const double back = std::sqrt(dot(toRadar, toRadar));
        double tauBack = 1.0;  // 回程单程植被透过率
        if (back > 2.0e-2) {
            const Vector3 backDir = mul(toRadar, 1.0 / back);
            const double muEff3 = std::max(std::abs(backDir[1]), 0.05);
            double cumVwc3 = 0.0;
            const SurfaceHit blocker = m_scene.walk(add(surf2.point, mul(surf2.normal, 1.0e-3)), backDir, back - 1.0e-2, m_cfg.maxLeafHits,
                [&](double, double leafArea, double) {
                    const double rawNadir = band.vwcPerLai * leafArea * muEff3;
                    const double used = std::min(rawNadir, std::max(0.0, band.maxVwc - cumVwc3));
                    if (!(used > 0.0)) return;
                    cumVwc3 += used;
                    tauBack *= std::exp(-band.wcmB * (used / muEff3));
                });
            if (blocker.hit) return;  // 回程被不透明面遮挡
        }
        const double secInc = std::acos(std::clamp(dot(surf2.normal, mul(refl, -1.0)), 0.0, 1.0)) / kDeg;
        const auto r1 = mw3d::evaluateOpaqueRadarReflectivity(kind, band, m_cfg.surface, localInc, props.temperatureK, props.soilMoisture);
        const auto r2 = mw3d::evaluateOpaqueRadarReflectivity(kind2, band, m_cfg.surface, secInc, props2.temperatureK, props2.soilMoisture);
        // 2026-12-15：三段路径各计一次单程植被透过：雷达→surf1 = √tau2、surf1→surf2 = √tau2s、surf2→雷达 = tauBack
        //   （原为 tau2·tau2s 两段双程、缺回程，等于把 surf1→surf2 段计了两次；互易路径 雷达→surf2→surf1→雷达 透过相同）。
        const double w = std::sqrt(tau2s) * weight;
        const double dbHh = w * r1[0] * r2[0], dbVv = w * r1[1] * r2[1];
        const double dbVh = stream::kRadarDihedralCrossRatio * 0.5 * (dbHh + dbVv);
        const auto global = stream::radarRotateBackscatter(dbVv, dbVh, dbHh, viewArr, normArr);
        const double pathLength = surf.distance + surf2.distance + back;
        // 二面角主导表面取离雷达更远的那一面（通常为立面/车身，地面为第一面时尤其如此）。
        const bool second = back > surf.distance;
        const bool ground2 = surf2.ground;
        // 2026-12-15：二面角面积取射线管截面 R1²·dΩ，不再除以 cosθ（原 /max(cosθ, 0.05) 在掠射下放大到 20 倍）。
        //   理由：一次散射的 σ⁰ 按单位表面积定义，面元面积 R²dΩ/cosθ 与掠射下 σ⁰ 的衰减相抵；二面角是镜面二次反射，
        //   反射功率只由射线管截获的功率（截面 R²dΩ，与表面倾角无关）决定，再除 cosθ 会让车载掠射下的地面–立面多径虚增。
        const double dihedralArea = surf.distance * surf.distance * solidAngle;
        push(pathLength, std::sqrt(tau2) * tauBack * global[static_cast<std::size_t>(m_r.polIndex)] * dihedralArea,
             second ? props2.kind : props.kind, second ? ground2 : isGround, 0.0, true);
    }

private:
    const Config& m_cfg;
    const Resolved& m_r;
    const ScatterScene& m_scene;
};

// ---------------------------------------------------------------- 检测
struct Detection {
    double range, alpha, eps;
    double powerS;     // 单元功率（S 单位，含噪声）
    double snrDb;
    double rcsDbsm;
    double radialVelocity;
    Vector3 position;
    int kind;
    bool ground;
    bool multipath;
};

// 根据配置及大气条件确定波形、分辨率和路径衰减参数。
Resolved resolve(const Config& cfg, const stream::MicrowaveAtmosphereConfig& atmosphere, std::vector<std::string>& warnings)
{
    Resolved r;
    const double f = cfg.frequencyGHz;
    r.lambda = kLightSpeed / (f * 1.0e9);
    r.rangeRes = kLightSpeed / (2.0 * cfg.bandwidthGHz * 1.0e9);
    r.maxRange = cfg.maxRangeM;
    r.fovAz = cfg.fovAzimuthDeg * kDeg;
    r.fovEl = cfg.fovElevationDeg * kDeg;
    r.resAz = std::min(cfg.azimuthResolutionDeg, 2.0 * cfg.fovAzimuthDeg) * kDeg;
    r.resEl = std::min(cfg.elevationResolutionDeg, std::max(2.0 * cfg.fovElevationDeg, 0.01)) * kDeg;
    r.bwAz = (cfg.beamwidthAzimuthDeg > 0.0 ? cfg.beamwidthAzimuthDeg : cfg.fovAzimuthDeg) * kDeg;
    r.bwEl = (cfg.beamwidthElevationDeg > 0.0 ? cfg.beamwidthElevationDeg : std::max(cfg.fovElevationDeg, 1.0)) * kDeg;
    r.raySpacing = (cfg.raySpacingDeg > 0.0 ? cfg.raySpacingDeg : std::min(cfg.azimuthResolutionDeg, cfg.elevationResolutionDeg) / 8.0) * kDeg;
    const double nAzRays = std::ceil(2.0 * r.fovAz / r.raySpacing), nElRays = std::ceil(std::max(2.0 * r.fovEl, r.raySpacing) / r.raySpacing);
    if (nAzRays * nElRays > static_cast<double>(kMaxRaysPerFrame)) {
        const double old = r.raySpacing;
        r.raySpacing *= std::sqrt(nAzRays * nElRays / static_cast<double>(kMaxRaysPerFrame));
        std::ostringstream msg;
        msg << "每帧射线数超过 " << kMaxRaysPerFrame << "，射线间距由 " << old / kDeg << "° 放宽为 " << r.raySpacing / kDeg << "°";
        warnings.push_back(msg.str());
    }
    r.nR = std::max(1, static_cast<int>(std::ceil(r.maxRange / r.rangeRes)));
    r.nA = std::max(1, static_cast<int>(std::lround(2.0 * r.fovAz / r.resAz)));
    r.nE = std::max(1, static_cast<int>(std::lround(2.0 * r.fovEl / r.resEl)));
    r.resAz = 2.0 * r.fovAz / r.nA;
    if (r.fovEl > 0.0) r.resEl = 2.0 * r.fovEl / r.nE;
    const std::size_t cells = static_cast<std::size_t>(r.nR) * static_cast<std::size_t>(r.nA) * static_cast<std::size_t>(r.nE);
    if (cells > kMaxCubeCells) {
        const double factor = static_cast<double>(cells) / static_cast<double>(kMaxCubeCells);
        const double old = r.rangeRes;
        r.rangeRes *= factor;
        r.nR = std::max(1, static_cast<int>(std::ceil(r.maxRange / r.rangeRes)));
        std::ostringstream msg;
        msg << "数据立方体超过 " << kMaxCubeCells << " 个单元，距离单元由 " << old << " m 放宽为 " << r.rangeRes << " m";
        warnings.push_back(msg.str());
    }
    // 雷达方程常数与噪声。
    const double pt = dbToLinear(cfg.transmitPowerDbm - 30.0);
    const double g = dbToLinear(cfg.antennaGainDbi);
    const double loss = dbToLinear(cfg.systemLossDb);
    r.radarConstant = pt * g * g * r.lambda * r.lambda / (std::pow(4.0 * kPi, 3.0) * loss);
    r.noiseW = kBoltzmann * kT0 * dbToLinear(cfg.noiseFigureDb) / (cfg.integrationTimeMs * 1.0e-3);
    r.noiseS = r.noiseW / r.radarConstant;
    // 水平路径比衰减：地面气温/水汽取 atmosphere.model 与 atmosphere.waterVapor（2 km 标高），可被 mmwave 键覆盖。
    bool known = true;
    const auto standard = stream::microwaveStandardAtmosphere(atmosphere.model, &known);
    r.airTemperatureK = std::isfinite(cfg.airTemperatureK) ? cfg.airTemperatureK
                       : (std::isfinite(atmosphere.surfaceTemperatureK) ? atmosphere.surfaceTemperatureK : standard.surfaceTemperatureK);
    r.waterVaporGm3 = std::isfinite(cfg.waterVaporDensityGm3) ? cfg.waterVaporDensityGm3
                     : atmosphere.waterVapor * 1.0e4 / (stream::kWaterVaporScaleHeightKm * 1000.0);  // g cm⁻² → g m⁻³
    const double kappaKm = stream::microwaveOxygenAbsorption(f, cfg.airPressureHpa, r.airTemperatureK) +
                           stream::microwaveWaterVaporAbsorption(f, cfg.airPressureHpa, r.airTemperatureK, r.waterVaporGm3) +
                           stream::microwaveCloudAbsorption(f, r.airTemperatureK, cfg.fogLiquidWaterGm3);
    r.kappaNpPerM = std::max(0.0, kappaKm) * 1.0e-3;
    // 2026-12-15：措辞更正：microwave_atmosphere.h 的氧气吸收为 60 GHz 复合线单线近似，并非一律偏低。
    if (f > 50.0 && f < 70.0)
        warnings.push_back("50–70 GHz 处于氧气吸收带：氧气吸收按 60 GHz 复合线单线近似，60 GHz 峰值附近（约 59–61 GHz）偏高、带翼偏低，"
                           "水平路径衰减仅供参考（可用 mmwave.waterVaporDensityGm3 等键核对）");
    r.polIndex = cfg.polarization == Polarization::VH ? 1 : (cfg.polarization == Polarization::HH ? 2 : 0);
    const int ntr = 2 * std::max(1, cfg.cfarTrainingCells);
    r.cfarAlpha.assign(static_cast<std::size_t>(ntr) + 1, 0.0);
    for (int n = 1; n <= ntr; ++n) r.cfarAlpha[static_cast<std::size_t>(n)] = n * (std::pow(cfg.pfa, -1.0 / n) - 1.0);
    const bool uav = cfg.platform == Platform::Uav, station = cfg.platform == Platform::Station;
    r.heightM = cfg.heightM > 0.0 ? cfg.heightM : (uav ? 30.0 : (station ? 1.5 : 0.8));
    r.speedMs = cfg.speedMs > 0.0 ? cfg.speedMs : (uav ? 8.0 : 10.0);
    r.tiltDeg = std::isfinite(cfg.tiltDeg) ? cfg.tiltDeg : (uav ? -45.0 : 0.0);
    return r;
}

struct FrameResult {
    std::vector<Detection> detections;
    std::vector<float> rangeAzimuth;  // nR × nA，第 0 行 = 最远距离单元
    long long contributions{0};
    long long invalidRcs{0};  // 2026-12-15：RCS 无法反算而跳过的检测点数
    double maxSnrDb{-300.0};
};

// 并行追踪当前帧射线，把散射贡献归入雷达单元并提取检测结果。
FrameResult processFrame(const Config& cfg, const Resolved& r, const ScatterScene& scene, const Pose& pose, int workers)
{
    FrameResult result;
    // 1. 射线追踪（并行），收集贡献。
    const long long nAz = std::max<long long>(1, static_cast<long long>(std::ceil(2.0 * r.fovAz / r.raySpacing)));
    const long long nEl = r.fovEl > 0.0 ? std::max<long long>(1, static_cast<long long>(std::ceil(2.0 * r.fovEl / r.raySpacing))) : 1;
    const double dAz = 2.0 * r.fovAz / static_cast<double>(nAz);
    // 2026-12-15：俯仰视场为 0（单行射线、俯仰角恒为 0）时，每条射线代表整个俯仰波束：dEl 取双程方向图在俯仰向的
    //   等效宽度 ∫g_el(ε)²dε = bwEl·√(π/(2 ln2))（g 为单程高斯、bwEl 为半功率半宽，与 gain() 同一方向图）；
    //   原先取 raySpacing，使功率随射线间距线性缩放。该近似假设场景在俯仰波束内与 ε=0 方向一致。
    const double dEl = r.fovEl > 0.0 ? 2.0 * r.fovEl / static_cast<double>(nEl) : r.bwEl * std::sqrt(kPi / (2.0 * std::log(2.0)));
    const std::size_t rows = static_cast<std::size_t>(nEl);
    std::vector<std::vector<Contribution>> perRow(rows);
    const Tracer tracer(cfg, r, scene);
    cpu::parallelRanges(rows, 1, workers, [&](std::size_t begin, std::size_t end) {
        for (std::size_t ie = begin; ie < end; ++ie) {
            const double epsCentre = r.fovEl > 0.0 ? -r.fovEl + (static_cast<double>(ie) + 0.5) * dEl : 0.0;
            const double solidAngle = dAz * dEl * std::cos(epsCentre);
            auto& out = perRow[ie];
            for (long long ia = 0; ia < nAz; ++ia) {
                // 分层随机抖动（逐帧、逐射线可复现）：避免规则射线栅格在地面形成等距离环状条纹。
                std::uint64_t jitter = splitmix(static_cast<std::uint64_t>(cfg.seed) ^ (static_cast<std::uint64_t>(pose.index) << 40U) ^
                                                (static_cast<std::uint64_t>(ie) << 20U) ^ static_cast<std::uint64_t>(ia));
                const double alpha = -r.fovAz + (static_cast<double>(ia) + uniform01(jitter)) * dAz;
                const double eps = r.fovEl > 0.0 ? -r.fovEl + (static_cast<double>(ie) + uniform01(jitter)) * dEl : 0.0;
                // 2026-12-15：射线相位种子（帧、俯仰行、方位列；与抖动序列去相关）。
                const std::uint64_t rayKey = splitmix(jitter ^ 0xbf58476d1ce4e5b9ULL);
                try { tracer.trace(pose, alpha, eps, solidAngle, rayKey, out); }
                catch (const std::exception&) {}  // 单条射线异常只丢弃该射线
            }
        }
    });
    // 2. 溅射到数据立方体（距离 × 方位 × 俯仰），记录中心单元的主导表面。
    const std::size_t nR = static_cast<std::size_t>(r.nR), nA = static_cast<std::size_t>(r.nA), nE = static_cast<std::size_t>(r.nE);
    const std::size_t cells = nR * nA * nE;
    std::vector<std::complex<float>> amp(cfg.coherent ? cells : 0);
    std::vector<float> power(cfg.coherent ? 0 : cells, 0.0f);
    std::vector<float> domPower(cells, 0.0f);
    std::vector<std::int8_t> domKind(cells, -1);
    std::vector<std::uint8_t> domGround(cells, 0);
    std::vector<std::uint8_t> domMultipath(cells, 0);
    const auto index = [&](std::size_t ir, std::size_t ia, std::size_t ie) { return (ie * nA + ia) * nR + ir; };
    const double inv2s2 = 1.0 / (2.0 * kPsfSigma * kPsfSigma);
    for (const auto& row : perRow) {
        result.contributions += static_cast<long long>(row.size());
        for (const auto& whole : row) {
          // 距离向展宽：分成 n 个等功率、随机相位的散射点（展宽不足半个距离单元时 n = 1）。
          const int pieces = whole.spread > 0.5 * r.rangeRes
              ? std::clamp(static_cast<int>(std::ceil(whole.spread / (0.5 * r.rangeRes))), 1, 64) : 1;
          for (int piece = 0; piece < pieces; ++piece) {
            Contribution c = whole;
            // 2026-12-15：每个片段的随机数由 (贡献相位种子, 片段序号) 派生，与遍历顺序无关；pieces == 1 时同样取随机相位
            //   （原先沿用几何相位，同一单元内同相叠加使相干功率随射线密度发散）。
            std::uint64_t pieceRng = splitmix(whole.phaseKey ^ (static_cast<std::uint64_t>(piece + 1) * 0x94d049bb133111ebULL));
            if (pieces > 1) {
                c.range = whole.range + ((static_cast<double>(piece) + uniform01(pieceRng)) / pieces - 0.5) * whole.spread;
                c.power = whole.power / pieces;
            }
            const double phase = 2.0 * kPi * uniform01(pieceRng);
            const double xr = c.range / r.rangeRes - 0.5;
            const double xa = (c.alpha + r.fovAz) / r.resAz - 0.5;
            const double xe = r.fovEl > 0.0 ? (c.eps + r.fovEl) / r.resEl - 0.5 : 0.0;
            const long long cr = std::lround(xr), ca = std::lround(xa), ce = std::lround(xe);
            const double a0 = std::sqrt(c.power);
            const std::complex<double> phasor = std::polar(1.0, phase);
            for (long long de = -kPsfRadius; de <= kPsfRadius; ++de) {
                const long long ie = ce + de;
                if (ie < 0 || ie >= static_cast<long long>(nE)) continue;
                const double we = std::exp(-(static_cast<double>(ie) - xe) * (static_cast<double>(ie) - xe) * inv2s2);
                for (long long da = -kPsfRadius; da <= kPsfRadius; ++da) {
                    const long long ia = ca + da;
                    if (ia < 0 || ia >= static_cast<long long>(nA)) continue;
                    const double wa = std::exp(-(static_cast<double>(ia) - xa) * (static_cast<double>(ia) - xa) * inv2s2);
                    for (long long dr = -kPsfRadius; dr <= kPsfRadius; ++dr) {
                        const long long ir = cr + dr;
                        if (ir < 0 || ir >= static_cast<long long>(nR)) continue;
                        const double wr = std::exp(-(static_cast<double>(ir) - xr) * (static_cast<double>(ir) - xr) * inv2s2);
                        const double w = we * wa * wr;
                        const std::size_t k = index(static_cast<std::size_t>(ir), static_cast<std::size_t>(ia), static_cast<std::size_t>(ie));
                        if (cfg.coherent) amp[k] += std::complex<float>(phasor * (a0 * w));
                        else power[k] += static_cast<float>(c.power * w * w);
                        const float pw = static_cast<float>(c.power * w * w);
                        if (pw > domPower[k]) {
                            domPower[k] = pw;
                            domKind[k] = static_cast<std::int8_t>(c.kind);
                            domGround[k] = c.ground ? 1 : 0;
                            domMultipath[k] = c.multipath ? 1 : 0;
                        }
                    }
                }
            }
          }
        }
    }
    // 3. 单元功率（S 单位）+ 热噪声。
    std::vector<double> cell(cells);
    std::uint64_t rng = splitmix(static_cast<std::uint64_t>(cfg.seed) * 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(pose.index) + 1U));
    const double noiseAmp = std::sqrt(0.5 * r.noiseS);
    for (std::size_t k = 0; k < cells; ++k) {
        double p;
        if (cfg.coherent) {
            std::complex<double> a(amp[k].real(), amp[k].imag());
            if (cfg.thermalNoise) a += std::complex<double>(noiseAmp * gaussian(rng), noiseAmp * gaussian(rng));
            p = std::norm(a);
        } else {
            p = power[k];
            if (cfg.thermalNoise) p += -r.noiseS * std::log(uniform01(rng));
        }
        cell[k] = p;
    }
    amp.clear(); amp.shrink_to_fit();
    // 4. CA-CFAR（沿距离）+ 绝对 SNR + 局部极大。
    const int guard = std::max(0, cfg.cfarGuardCells), train = std::max(1, cfg.cfarTrainingCells);
    const double minSnr = dbToLinear(cfg.minSnrDb);
    std::vector<double> prefix(nR + 1);
    std::vector<Detection> found;
    for (std::size_t ie = 0; ie < nE; ++ie) {
        for (std::size_t ia = 0; ia < nA; ++ia) {
            const std::size_t base = index(0, ia, ie);
            prefix[0] = 0.0;
            for (std::size_t ir = 0; ir < nR; ++ir) prefix[ir + 1] = prefix[ir] + cell[base + ir];
            for (std::size_t ir = 0; ir < nR; ++ir) {
                const double p = cell[base + ir];
                if (p < minSnr * r.noiseS) continue;
                // 训练单元：两侧 [ir−G−T, ir−G−1] 与 [ir+G+1, ir+G+T]，越界部分截断。
                const long long lo0 = static_cast<long long>(ir) - guard - train, lo1 = static_cast<long long>(ir) - guard - 1;
                const long long hi0 = static_cast<long long>(ir) + guard + 1, hi1 = static_cast<long long>(ir) + guard + train;
                double sum = 0.0;
                int count = 0;
                const auto take = [&](long long a, long long b) {
                    a = std::max<long long>(a, 0);
                    b = std::min<long long>(b, static_cast<long long>(nR) - 1);
                    if (b < a) return;
                    sum += prefix[static_cast<std::size_t>(b) + 1] - prefix[static_cast<std::size_t>(a)];
                    count += static_cast<int>(b - a + 1);
                };
                take(lo0, lo1);
                take(hi0, hi1);
                if (count <= 0) continue;
                // 2026-12-15：查预计算表 α(count)（count ≤ 2·训练单元，越界时回退现算）。
                const double alphaCfar = static_cast<std::size_t>(count) < r.cfarAlpha.size()
                    ? r.cfarAlpha[static_cast<std::size_t>(count)] : count * (std::pow(cfg.pfa, -1.0 / count) - 1.0);
                const double mean = std::max(sum / count, r.noiseS);
                if (p <= alphaCfar * mean) continue;
                // 3×3×3 局部极大。
                bool peak = true;
                for (int de = -1; de <= 1 && peak; ++de)
                    for (int da = -1; da <= 1 && peak; ++da)
                        for (int dr = -1; dr <= 1; ++dr) {
                            if (!de && !da && !dr) continue;
                            const long long e2 = static_cast<long long>(ie) + de, a2 = static_cast<long long>(ia) + da, r2 = static_cast<long long>(ir) + dr;
                            if (e2 < 0 || a2 < 0 || r2 < 0 || e2 >= static_cast<long long>(nE) || a2 >= static_cast<long long>(nA) || r2 >= static_cast<long long>(nR)) continue;
                            if (cell[index(static_cast<std::size_t>(r2), static_cast<std::size_t>(a2), static_cast<std::size_t>(e2))] > p) { peak = false; break; }
                        }
                if (!peak) continue;
                // 抛物线细化（对数功率）。
                const auto refine = [&](long long i, long long n, auto valueAt) {
                    if (i <= 0 || i >= n - 1) return 0.0;
                    const double y0 = std::log(std::max(valueAt(i - 1), 1e-300)), y1 = std::log(p), y2 = std::log(std::max(valueAt(i + 1), 1e-300));
                    const double denom = y0 - 2.0 * y1 + y2;
                    return denom < 0.0 ? std::clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) : 0.0;
                };
                const double dr = refine(static_cast<long long>(ir), static_cast<long long>(nR), [&](long long i) { return cell[base + static_cast<std::size_t>(i)]; });
                const double da = refine(static_cast<long long>(ia), static_cast<long long>(nA), [&](long long i) { return cell[index(ir, static_cast<std::size_t>(i), ie)]; });
                const double dee = refine(static_cast<long long>(ie), static_cast<long long>(nE), [&](long long i) { return cell[index(ir, ia, static_cast<std::size_t>(i))]; });
                Detection d{};
                d.range = (static_cast<double>(ir) + 0.5 + dr) * r.rangeRes;
                d.alpha = (static_cast<double>(ia) + 0.5 + da) * r.resAz - r.fovAz;
                d.eps = r.fovEl > 0.0 ? (static_cast<double>(ie) + 0.5 + dee) * r.resEl - r.fovEl : 0.0;
                d.powerS = p;
                d.snrDb = linearToDb(p / r.noiseS);
                const Vector3 dir = normalized(add(add(mul(pose.boresight, std::cos(d.eps) * std::cos(d.alpha)),
                                                       mul(pose.right, std::cos(d.eps) * std::sin(d.alpha))),
                                                   mul(pose.up, std::sin(d.eps))));
                const double g = std::exp(-std::log(2.0) * ((d.alpha / r.bwAz) * (d.alpha / r.bwAz) + (d.eps / r.bwEl) * (d.eps / r.bwEl)));
                const double t = std::exp(-r.kappaNpPerM * 2.0 * d.range);
                const double signal = std::max(p - (cfg.thermalNoise ? r.noiseS : 0.0), 1e-30 * r.noiseS);
                const double r2 = d.range * d.range;
                // 2026-12-15：方向图增益下溢（波束很窄而检测在视场边缘）或大气透过率≈0 时，雷达方程无法反算 RCS
                //   （原先写出 inf）：跳过该点并计数，由 simulate 写 warning。
                const double denom = g * g * t;
                const double rcs = denom > 1.0e-30 ? signal * r2 * r2 / denom : std::numeric_limits<double>::quiet_NaN();
                if (!std::isfinite(rcs)) { ++result.invalidRcs; continue; }
                d.rcsDbsm = linearToDb(rcs);
                d.radialVelocity = -dot(pose.velocity, dir);
                d.position = add(pose.origin, mul(dir, d.range));
                d.kind = domKind[base + ir];  // -1 = 该单元没有场景回波（热噪声虚警）
                d.ground = domGround[base + ir] != 0;
                d.multipath = domMultipath[base + ir] != 0;
                found.push_back(d);
            }
        }
    }
    if (static_cast<int>(found.size()) > cfg.maxDetections) {
        std::nth_element(found.begin(), found.begin() + cfg.maxDetections, found.end(),
                         [](const Detection& a, const Detection& b) { return a.powerS > b.powerS; });
        found.resize(static_cast<std::size_t>(cfg.maxDetections));
    }
    std::sort(found.begin(), found.end(), [](const Detection& a, const Detection& b) { return a.range < b.range; });
    result.detections = std::move(found);
    // 5. 距离–方位 SNR 图（俯仰取最大），第 0 行 = 最远距离单元。
    if (cfg.rangeAzimuthMap) {
        result.rangeAzimuth.assign(nR * nA, -300.0f);
        for (std::size_t ie = 0; ie < nE; ++ie)
            for (std::size_t ia = 0; ia < nA; ++ia)
                for (std::size_t ir = 0; ir < nR; ++ir) {
                    const float v = static_cast<float>(linearToDb(cell[index(ir, ia, ie)] / r.noiseS));
                    float& dst = result.rangeAzimuth[(nR - 1 - ir) * nA + ia];
                    dst = std::max(dst, v);
                    result.maxSnrDb = std::max(result.maxSnrDb, static_cast<double>(v));
                }
    }
    return result;
}

}  // namespace

// 将网格输入包装为散射场景，转交共用雷达模拟入口。
Result simulate(const Config& config, SceneInput input, const std::string& outputDirectory, int threads, const Progress& progress)
{
    const MeshScatterScene scene(input);
    return simulate(config, scene, outputDirectory, threads, progress);
}

// 基于统一散射接口生成平台位姿，逐帧成像并写出雷达产品。
Result simulate(const Config& config, const ScatterScene& scene, const std::string& outputDirectory, int threads, const Progress& progress)
{
    Result result;
    result.warnings = config.warnings;
    if (config.surface.bands.empty()) throw std::runtime_error("mmWave: surface band is missing");
    const Resolved r = resolve(config, config.surface.atmosphere, result.warnings);
    if (!scene.hasGround()) result.warnings.push_back("场景没有地面：传感器高度与离地高度按 0 m 基准");
    const std::vector<Pose> poses = buildPoses(config, r, scene, result.warnings);
    result.frames = static_cast<int>(poses.size());

    // 2026-12-15：outputDirectory 为本地代码页窄字符串（与 lidar.cpp 同一约定），不能按 UTF-8 解码。
    const std::filesystem::path directory(outputDirectory);
    std::filesystem::create_directories(directory);
    std::string prefix = config.fileName.empty() ? std::string("mmwave") : config.fileName;
    for (char& c : prefix)
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') c = '_';
    const auto lasPath = directory / std::filesystem::u8path(prefix + ".las");
    const auto csvPath = directory / std::filesystem::u8path(prefix + "_points.csv");
    const auto summaryPath = directory / std::filesystem::u8path(prefix + "_summary.json");
    pointcloud::LasWriter las(lasPath, {config.originEast, config.originNorth, config.originHeight}, config.epsg,
                              "STREAM Studio mmWave radar", "mmWave");
    std::ofstream csv(csvPath, std::ios::trunc | std::ios::binary);
    if (!csv) throw std::runtime_error("mmWave: cannot write " + pathString(csvPath));
    csv << "frame,time_s,x_east_m,y_north_m,z_m,range_m,azimuth_deg,elevation_deg,radial_velocity_ms,rcs_dbsm,snr_db,"
           "surface_kind,class,multipath,sensor_east_m,sensor_north_m,sensor_z_m\n";
    csv << std::fixed << std::setprecision(4);

    const int workers = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::ostringstream framesJson;
    long long invalidRcs = 0;  // 2026-12-15
    for (const auto& pose : poses) {
        const FrameResult frame = processFrame(config, r, scene, pose, workers);
        std::vector<pointcloud::LasPoint> points;
        points.reserve(frame.detections.size());
        const double sx = scene.north(pose.origin), sy = scene.east(pose.origin);
        for (const auto& d : frame.detections) {
            const double north = scene.north(d.position), east = scene.east(d.position);
            const double hag = d.position[1] - scene.groundHeight(north, east, scene.centreGround());
            pointcloud::LasPoint p;
            p.x = east + config.originEast;
            p.y = north + config.originNorth;
            p.z = d.position[1] + config.originHeight;
            p.gpsTime = pose.time;
            // 强度 = RCS：−40…+40 dBsm 线性映射到 0…65535。
            p.intensity = static_cast<std::uint16_t>(std::lround(std::clamp((d.rcsDbsm + 40.0) / 80.0, 0.0, 1.0) * 65535.0));
            // 热噪声虚警（单元内无场景回波）记 ASPRS 7（噪声）。
            p.classification = d.kind < 0 ? 7 : pointcloud::asprsClass(d.kind, d.ground, hag);
            p.scanAngleRank = static_cast<std::int8_t>(std::clamp(std::lround(d.alpha / kDeg), -90L, 90L));
            p.userData = static_cast<std::uint8_t>(d.kind >= 0 ? d.kind : 255);
            p.source = static_cast<std::uint16_t>(std::min(pose.index + 1, 65535));
            points.push_back(p);
            csv << pose.index << ',' << pose.time << ',' << p.x << ',' << p.y << ',' << p.z << ',' << d.range << ','
                << d.alpha / kDeg << ',' << d.eps / kDeg << ',' << d.radialVelocity << ',' << d.rcsDbsm << ',' << d.snrDb << ','
                << d.kind << ',' << static_cast<int>(p.classification) << ',' << (d.multipath ? 1 : 0) << ','
                << sy + config.originEast << ',' << sx + config.originNorth << ',' << pose.origin[1] + config.originHeight << '\n';
        }
        las.write(points);
        result.detections += static_cast<long long>(frame.detections.size());
        invalidRcs += frame.invalidRcs;
        if (config.rangeAzimuthMap && !frame.rangeAzimuth.empty()) {
            char name[32];
            std::snprintf(name, sizeof(name), "_ra_f%03d.tif", pose.index);
            const auto tif = directory / std::filesystem::u8path(prefix + name);
            pointcloud::writeFloatTiff(tif, r.nA, r.nR, frame.rangeAzimuth);
            result.files.push_back(pathString(tif));
        }
        framesJson << (pose.index ? ",\n    " : "\n    ") << std::setprecision(10) << "{\"frame\": " << pose.index
                   << ", \"time\": " << pose.time << ", \"north\": " << pose.north << ", \"east\": " << pose.east
                   << ", \"height\": " << pose.origin[1] << ", \"boresightAzimuthDeg\": " << pose.azimuthDeg
                   << ", \"tiltDeg\": " << pose.tiltDeg << ", \"speedMs\": " << pose.speed
                   << ", \"contributions\": " << frame.contributions << ", \"detections\": " << frame.detections.size() << "}";
        if (progress) progress(static_cast<double>(pose.index + 1) / static_cast<double>(poses.size()));
    }
    las.close();
    csv.close();
    if (csv.fail()) throw std::runtime_error("mmWave: failed writing " + pathString(csvPath));
    if (invalidRcs > 0)  // 2026-12-15
        result.warnings.push_back("有 " + std::to_string(invalidRcs) + " 个检测点因方向图增益或大气透过率过小无法反算 RCS，已跳过");
    result.files.insert(result.files.begin(), {pathString(lasPath), pathString(csvPath)});
    const long long nAz = static_cast<long long>(std::ceil(2.0 * r.fovAz / r.raySpacing));
    const long long nEl = r.fovEl > 0.0 ? static_cast<long long>(std::ceil(2.0 * r.fovEl / r.raySpacing)) : 1;
    result.raysPerFrame = nAz * nEl;

    // 摘要 JSON。
    const double sigmaMin100 = dbToLinear(config.minSnrDb) * r.noiseS * 1.0e8;  // 100 m 视轴处的最小可检测 RCS
    std::ostringstream js;
    js << std::setprecision(10);
    js << "{\n  \"format\": \"stream-mmwave-summary\",\n  \"version\": 1,\n";
    js << "  \"platform\": " << jsonString(platformName(config.platform)) << ",\n";
    js << "  \"frequencyGHz\": " << config.frequencyGHz << ",\n  \"wavelengthMm\": " << r.lambda * 1000.0 << ",\n";
    js << "  \"bandwidthGHz\": " << config.bandwidthGHz << ",\n  \"rangeResolutionM\": " << r.rangeRes << ",\n";
    js << "  \"polarization\": " << jsonString(polarizationName(config.polarization)) << ",\n";
    js << "  \"maxRangeM\": " << r.maxRange << ",\n";
    js << "  \"fovAzimuthDeg\": " << config.fovAzimuthDeg << ", \"fovElevationDeg\": " << config.fovElevationDeg << ",\n";
    js << "  \"azimuthResolutionDeg\": " << r.resAz / kDeg << ", \"elevationResolutionDeg\": " << r.resEl / kDeg << ",\n";
    js << "  \"beamwidthAzimuthDeg\": " << r.bwAz / kDeg << ", \"beamwidthElevationDeg\": " << r.bwEl / kDeg << ",\n";
    js << "  \"raySpacingDeg\": " << r.raySpacing / kDeg << ", \"raysPerFrame\": " << result.raysPerFrame << ",\n";
    js << "  \"cube\": {\"range\": " << r.nR << ", \"azimuth\": " << r.nA << ", \"elevation\": " << r.nE << "},\n";
    js << "  \"transmitPowerDbm\": " << config.transmitPowerDbm << ", \"antennaGainDbi\": " << config.antennaGainDbi
       << ", \"noiseFigureDb\": " << config.noiseFigureDb << ", \"integrationTimeMs\": " << config.integrationTimeMs
       << ", \"systemLossDb\": " << config.systemLossDb << ",\n";
    js << "  \"noiseFloorDbm\": " << linearToDb(r.noiseW) + 30.0 << ",\n";
    js << "  \"minDetectableRcsAt100mDbsm\": " << linearToDb(sigmaMin100) << ",\n";
    js << "  \"pfa\": " << config.pfa << ", \"minSnrDb\": " << config.minSnrDb << ", \"cfarGuardCells\": " << config.cfarGuardCells
       << ", \"cfarTrainingCells\": " << config.cfarTrainingCells << ",\n";
    js << "  \"coherent\": " << (config.coherent ? "true" : "false") << ", \"thermalNoise\": " << (config.thermalNoise ? "true" : "false")
       << ", \"multipath\": " << (config.multipath ? "true" : "false") << ",\n";
    js << "  \"airTemperatureK\": " << r.airTemperatureK << ", \"waterVaporDensityGm3\": " << r.waterVaporGm3
       << ", \"fogLiquidWaterGm3\": " << config.fogLiquidWaterGm3
       << ", \"twoWayAttenuationDbPerKm\": " << 2.0 * r.kappaNpPerM * 1000.0 * 4.342944819032518 << ",\n";
    js << "  \"frames\": " << result.frames << ",\n  \"detections\": " << result.detections << ",\n";
    if (const auto extra = scene.summaryJson(); !extra.empty()) js << "  \"sceneDiagnostics\": " << extra << ",\n";  // 2026-12-15
    js << "  \"coordinates\": " << jsonString("X=东、Y=北、Z=高（m）= 工程局部坐标（场景西南角为原点）+ mmwave.originEast/originNorth/originHeight") << ",\n";
    js << "  \"lasFields\": " << jsonString("强度 = RCS（−40…+40 dBsm → 0…65535）；分类同激光雷达（ASPRS 2 地面、3/4/5 植被、6 建筑、9 水体、1 其他/金属、7 热噪声虚警）；user data = 表面类别（0 土壤 1 植被 2 水 3 建筑 4 木质 5 金属 6 其他，255 噪声）；点源 ID = 帧号 + 1；GPS 时间 = 帧时间（s）；扫描角 = 方位角（度，右正）") << ",\n";
    js << "  \"rangeAzimuthMap\": " << jsonString("float32 TIFF，宽 = 方位单元（左 = −视场，右正），高 = 距离单元，第 0 行 = 最远距离；值 = 俯仰最大的单元 SNR（dB）") << ",\n";
    js << "  \"csvColumns\": " << jsonString("frame 帧号、time_s 帧时间、x_east_m/y_north_m/z_m 点位、range_m 距离、azimuth_deg 方位（右正）、elevation_deg 俯仰（上正）、radial_velocity_ms 径向速度、rcs_dbsm 反演 RCS、snr_db、surface_kind 主导表面类别（−1 = 热噪声虚警）、class ASPRS 分类、multipath 1 = 主导贡献来自二次反射（二面角；地面参与时可能出现在地下的多径虚像）、sensor_* 传感器位置") << ",\n";
    js << "  \"radialVelocity\": " << jsonString("−v_平台·视线方向（m/s，远离为正）；场景静止，未做多普勒维分辨") << ",\n";
    js << "  \"poses\": [" << framesJson.str() << "\n  ],\n";
    js << "  \"files\": [";
    for (std::size_t k = 0; k < result.files.size(); ++k) js << (k ? ", " : "") << jsonString(result.files[k]);
    js << "],\n  \"warnings\": [";
    for (std::size_t k = 0; k < result.warnings.size(); ++k) js << (k ? ", " : "") << jsonString(result.warnings[k]);
    js << "]\n}\n";
    std::ofstream summary(summaryPath, std::ios::trunc | std::ios::binary);
    if (!summary) throw std::runtime_error("mmWave: cannot write " + pathString(summaryPath));
    const std::string text = js.str();
    summary.write(text.data(), static_cast<std::streamsize>(text.size()));
    summary.close();
    result.files.push_back(pathString(summaryPath));
    return result;
}

}  // namespace histream::mmwave
