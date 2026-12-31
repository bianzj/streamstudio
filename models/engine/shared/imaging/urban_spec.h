// ==========================================================================
// 文件：urban_spec.h
// 功能：城市地类参数（TiRT 移植 T4，2026-12-06）：建筑几何与屋顶 / 墙面 / 街道的光学、热学参数，
//       地类表（classes.json 的 "urban"）与运行配置（surface.urban）共用的解析。
// 参数（JSON 键）：
//   length、width、height（m）、density（栋 m⁻²）、azimuth（度，长边法向方位，自北顺时针）——单一建筑类；
//   roofReflectance、wallReflectance、streetReflectance：可见–短波红外反射率，数或与光学波段一一对应的数组；
//     街道缺省取地类的 ground.reflectance（平地面）或 0.15；屋顶、墙面缺省用内置物理光谱 UrbanRoof / UrbanWall
//     （2026-12-15；原缺省 0.20 / 0.25 常数）；
//   roofEmissivity、wallEmissivity、streetEmissivity：热红外发射率；缺省屋顶 0.95、墙面 0.92（TiRT rebalance_urban
//     的缺省值）、街道取地类的 ground.emissivity；
//   能量平衡（T5）：roofConductivity、wallConductivity（W m-1 K-1）、roofCapacity、wallCapacity（J m-3 K-1）、
//     wallThickness、roofThickness（m）、indoorTemperature（K）、indoorHeatTransferCoefficient（W m-2 K-1，室内 Robin 边界，
//     缺省 7.69，2026-12-08 公式统一；2026-12-09 起旧键 indoorConvection 只作别名）——见 docs/stream.md。
// 约定：parseUrbanSpec 不抛异常；参数不可用时返回 false 并给出原因，调用方按原来的均质冠层处理并标注。
// ==========================================================================

#pragma once
#include "physics/urban.h"
#include "../physics/unified_exchange.h"

#include <string>
#include <vector>

class CPLJSONObject;

namespace stream {

struct UrbanSpec {
    bool enabled = false;
    UrbanBuilding building;
    // 2026-12-15：屋顶 / 墙面缺省改为空（= 未手填），光学用内置物理光谱 UrbanRoof / UrbanWall 的波段值，
    // EB 用同一光谱的太阳加权宽带值（image.cpp）；手填的数或数组照旧。原缺省 {0.20} / {0.25} 全波段常数。
    std::vector<double> roofReflectance, wallReflectance, streetReflectance;  // empty: builtin spectrum (roof/wall) / class ground value (street)
    double roofEmissivity = 0.95, wallEmissivity = 0.92, streetEmissivity = -1.0;          // < 0: class ground value
    // 能量平衡（T5）的建筑热学参数（TiRT heat_conduction / evapo 的缺省值：urban_lambda 1.5、urban_cs 1e6、
    // urban_wall_thickness 0.5、3 层；屋顶与墙面可分开给，供暖边界采用 STREAM 统一缺省）。
    double roofConductivity = 1.5, wallConductivity = 1.5;
    double roofCapacity = 1.0e6, wallCapacity = 1.0e6;
    double roofThickness = 0.5, wallThickness = 0.5;
    double indoorTemperature = unified::kIndoorTemperature;
    // 2026-12-08 公式统一（规范 §1.18）：室内 Robin 边界综合换热系数 h_in（W m-2 K-1，ISO 6946 Rsi = 0.13 → 7.69）。
    // 2026-12-09 方法选项（决定 #14）：JSON 键统一为 indoorHeatTransferCoefficient（与 FacetEB 同名）；旧键 indoorConvection 为别名。
    double indoorHeatTransferCoefficient = unified::kIndoorConvection;

    // 第 band 个光学波段（共 bands 个）的反射率：数组长度与波段数相同时按波段取，否则取第一个值；空数组返回 fallback。
    static double at(const std::vector<double>& values, size_t band, size_t bands, double fallback)
    {
        if (values.empty()) return fallback;
        return values.size() == bands && band < values.size() ? values[band] : values.front();
    }
    // 2026-12-15：同上，但未手填（values 为空）时取内置物理光谱的波段值 builtin[band]，光谱也不可用时才取 fallback。
    static double at(const std::vector<double>& values, size_t band, size_t bands, const std::vector<double>& builtin, double fallback)
    {
        if (values.empty()) return band < builtin.size() ? builtin[band] : fallback;
        return at(values, band, bands, fallback);
    }
    // 2026-12-15：EB 宽带反照率：手填时取各值算术平均（与原写法相同），未手填取内置光谱的太阳加权宽带值 builtinBroadband。
    static double broadband(const std::vector<double>& values, double builtinBroadband)
    {
        if (values.empty()) return builtinBroadband;
        double sum = 0.0;
        for (const double v : values) sum += v;
        return sum / static_cast<double>(values.size());
    }
};

bool parseUrbanSpec(const CPLJSONObject& object, UrbanSpec& spec, std::string& problem);

}  // namespace stream
