// ==========================================================================
// 文件：ray_scene.h
// 功能：主动传感器（激光雷达、毫米波雷达）共用的 CPU 三角网格射线场景：全场景 TriangleBvh + 只含地面网格的
//   groundBvh、逐三角形局部法向、场景顶/底高度、地面高程查询与工程坐标 ↔ 世界坐标换算。
// 坐标：世界坐标与 RayTracing 场景一致（原点在场景水平中心，x = 北 − Sx/2，y = 高，z = 东 − Sy/2）；
//   工程坐标（北、东、高）以场景西南角为水平原点。
// 调用方：shared/physics/lidar.cpp、shared/physics/mmwave_radar.cpp。
// ==========================================================================

#pragma once

#include "../../raytracing/cpu_ray_bvh.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace histream::rayscene {

using raytracing::Instance;
using raytracing::Ray;
using raytracing::Triangle;
using raytracing::TriangleHit;
using raytracing::Vector3;

struct Input {
    std::vector<std::vector<Triangle>> meshes;  // 局部坐标三角形
    std::vector<Instance> instances;            // 网格下标 + 局部↔世界变换
    std::vector<char> ground;                   // 与 meshes 一一对应：1 = 地面/背景网格
    double sizeNorth{100.0};                    // 场景南北范围 Sx（m）
    double sizeEast{100.0};                     // 场景东西范围 Sy（m）
};

// 向量小工具（double）。
Vector3 add(const Vector3& a, const Vector3& b);
Vector3 sub(const Vector3& a, const Vector3& b);
Vector3 mul(const Vector3& a, double s);
double dot(const Vector3& a, const Vector3& b);
Vector3 cross(const Vector3& a, const Vector3& b);
Vector3 normalized(const Vector3& a);  // 零长度或非有限时返回 (0,−1,0)
// 工程方向分量（北、东、上）→ 世界向量。
inline Vector3 neu(double north, double east, double up) { return {north, up, east}; }

// 可复现随机数（SplitMix64）：同一种子在任何线程划分下结果一致。
inline std::uint64_t splitmix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}
// 更新调用方随机状态，用高 53 位构造均匀样本。
inline double uniform01(std::uint64_t& state)  // (0, 1)
{
    state = splitmix(state);
    return (static_cast<double>(state >> 11U) + 0.5) * (1.0 / 9007199254740992.0);
}
// 通过两次均匀抽样做 Box–Muller 变换，返回标准正态样本。
inline double gaussian(std::uint64_t& state)  // N(0, 1)
{
    const double u1 = uniform01(state), u2 = uniform01(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// 主动传感器场景的公共几何接口（激光雷达、毫米波雷达的扫描与点位换算只依赖它）：场景水平范围、地面高程与
// 工程坐标 ↔ 世界坐标换算。三角网格（Scene）与体元（shared/physics/voxel_active.cpp）各自实现。
class ActiveGeometry {
public:
    virtual ~ActiveGeometry() = default;
    virtual double sizeNorth() const = 0;
    virtual double sizeEast() const = 0;
    virtual bool hasGround() const = 0;
    virtual double centreGround() const = 0;  // 场景中心地面高程（世界 y）
    // 地面高程（世界 y）：无地面或未命中时返回 fallback。
    virtual double groundHeight(double north, double east, double fallback) const = 0;

    // 减去场景半宽与半长，将北、东、高映射为世界 X、Z、Y。
    Vector3 world(double north, double east, double up) const { return {north - 0.5 * sizeNorth(), up, east - 0.5 * sizeEast()}; }
    // 将世界 X 坐标平移回工程北向坐标。
    double north(const Vector3& w) const { return w[0] + 0.5 * sizeNorth(); }
    // 将世界 Z 坐标平移回工程东向坐标。
    double east(const Vector3& w) const { return w[2] + 0.5 * sizeEast(); }
};

class Scene : public ActiveGeometry {
public:
    // 抛出异常：没有网格实例、实例引用了不存在的网格。errorPrefix 用于异常信息（如 "LiDAR"）。
    Scene(Input input, const char* errorPrefix);

    // 查询全场景 BVH 内离射线原点最近的有效三角形交点。
    std::optional<TriangleHit> closestHit(const Ray& ray) const { return m_bvh->closestHit(ray); }
    // 仅判断射线区间是否存在遮挡，无须返回最近交点。
    bool occluded(const Ray& ray) const { return m_bvh->occluded(ray); }
    // 根据命中实例找到其引用的网格，用于材质查询。
    std::size_t meshOf(const TriangleHit& hit) const { return m_instances[hit.instance].mesh; }
    Vector3 normal(const TriangleHit& hit) const;  // 世界坐标几何法向（未翻转）
    // 以地面专用 BVH 是否存在判断能否进行地面测高。
    bool hasGround() const override { return static_cast<bool>(m_groundBvh); }
    // 地面高程（世界 y）：自场景顶向下追踪地面网格；无地面或未命中时返回 fallback。
    double groundHeight(double north, double east, double fallback) const override;

    // 返回场景在世界 X 轴上的跨度。
    double sizeNorth() const override { return m_sizeNorth; }
    // 返回场景在世界 Z 轴上的跨度。
    double sizeEast() const override { return m_sizeEast; }
    // 提供几何上界，供确定向下测高射线的起点。
    double top() const { return m_top; }
    // 返回场景包围盒的竖向下界。
    double bottom() const { return m_bottom; }
    // 返回场景水平中心的地面世界 Y 坐标。
    double centreGround() const override { return m_centreGround; }  // 场景中心地面高程

private:
    double m_sizeNorth{100.0}, m_sizeEast{100.0};
    std::unique_ptr<raytracing::TriangleBvh> m_bvh;
    std::unique_ptr<raytracing::TriangleBvh> m_groundBvh;
    std::vector<std::vector<Vector3>> m_localNormals;  // [mesh][triangle]
    std::vector<Instance> m_instances;
    double m_top{1.0};
    double m_bottom{0.0};
    double m_centreGround{0.0};
};

}  // namespace histream::rayscene
