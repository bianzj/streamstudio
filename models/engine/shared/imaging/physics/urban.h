// ==========================================================================
// 文件：urban.h
// 功能：城市（建筑、街道、墙面、屋顶，可带街道植被）的光学方向反射率与热红外组分有效发射率
//       （TiRT 移植 T4，2026-12-06，standard 闭合）。
// 主要接口：
//   1. UrbanBuilding：单一建筑类（长、宽、高、密度 = 每平方米栋数、朝向）
//   2. UrbanCanopy：街道植被（均质 hom3 / 垄行 row3 / 树冠 crown2，与平地冠层同一套闭合）
//   3. urbanWallExchange：街道 + 四面墙的互易视角因子（optical_urban.wall_exchange）
//   4. urbanThermalWeights：8 组分有效发射率 [墙光照, 墙阴影, 街道光照, 街道阴影, 屋顶光照, 屋顶阴影,
//      叶片光照, 叶片阴影]（urban_veg / urban 的几何光学一次项 + urban_radiosity 的街道-墙面全阶交换 +
//      街道植被的节点辐射度散射）；没有植被时后两项为 0
//   5. urbanReflectance：方向反射率（optical_urban.urban_reflectance 的裸城市分支；有植被时
//      optical_urban_layer.reflectance：植被作为街道边界与墙面-街道辐射度耦合）
// 来源：TiRT base/urban.py、urban_veg.py（calculate_direct_emissivity）、urban_radiosity.py、optical_urban.py、
//       optical_urban_layer.py、brightness.py、canopy_closure.py；对照见 tests/stream/data/tirt_parity_t4.txt。
// 约定：角度为度，方位自北顺时针；建筑朝向 = 长边法向方位（TiRT laa），宽边法向 = 朝向 + 90°；
//       与 TiRT 一样只支持一个建筑类（urban_radiosity 的要求）；只有 double 版本。
// ==========================================================================

#pragma once
#include "radiosity.h"
#include "structured_canopy.h"

#include <array>

namespace stream {

struct UrbanBuilding {
    double length = 10.0, width = 10.0, height = 20.0, density = 0.0015, azimuth = 0.0;
    // 根据单体底面积与建筑面密度计算屋顶覆盖比例。
    double footprint() const { return length * width * density; }
    // 参数可用：有限、非负，屋顶覆盖 < 1。高度或密度为 0 时退化为平面（街道 + 植被）。
    bool valid() const;
    // 建筑密度或任一尺寸非正时不生成三维建筑贡献。
    bool empty() const { return !(density > 0.0) || !(height > 0.0) || !(length > 0.0) || !(width > 0.0); }
};

// 街道植被。structure 为空或均质时按 hom3；垄行 / 树冠需要 nodes（structuredNodes 的结果）。
struct UrbanCanopy {
    double lai = 0.0, hotspot = 0.2;
    const CanopyStructure* structure = nullptr;
    const CanopyNodes* nodes = nullptr;
    bool present() const;
};

// 街道（0）与四面墙（1–4：朝向、+90°、+180°、+270°）之间的视角因子、天空视角与墙面积（每单位地面）。
struct UrbanExchange {
    double matrix[5][5]{};
    double sky[5]{};
    double wallAreas[4]{};
    bool ok = false;
};
UrbanExchange urbanWallExchange(const UrbanBuilding& building, double sourceHeight = 0.0);

// 热红外 8 组分有效发射率（黑天空）；辐亮度 = Σ w_k B(T_k)。exchange 可传入缓存的 urbanWallExchange(building, 0)。
std::array<double, 8> urbanThermalWeights(const UrbanBuilding& building, const UrbanCanopy& canopy, double leafEmissivity,
                                          double streetEmissivity, double wallEmissivity, double roofEmissivity,
                                          double viewZenithDeg, double viewAzimuthDeg, double sunZenithDeg,
                                          double sunAzimuthDeg, const UrbanExchange* exchange = nullptr);

// 方向反射率（水平面总辐照为参照）；diffuse 为天空漫射份额，sunlit 为假时没有直射。
double urbanReflectance(const UrbanBuilding& building, const UrbanCanopy& canopy, double roofReflectance,
                        double wallReflectance, double streetReflectance, double leafReflectance, double leafTransmittance,
                        double viewZenithDeg, double viewAzimuthDeg, double sunZenithDeg, double sunAzimuthDeg,
                        double diffuseFraction, bool sunlit, const UrbanExchange* exchange = nullptr);

// 冠层的单位光束 / 单位天空全阶逃逸反照率（canopy_closure.beam_albedo / sky_albedo），城市光学用。
double canopyBeamAlbedo(const UrbanCanopy& canopy, double leafReflectance, double leafTransmittance, double soilReflectance,
                        double sunZenithDeg, double sunAzimuthDeg);
double canopySkyAlbedo(const UrbanCanopy& canopy, double leafReflectance, double leafTransmittance, double soilReflectance);

}  // namespace stream
