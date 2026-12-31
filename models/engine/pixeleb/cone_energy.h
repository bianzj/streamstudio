// ==========================================================================
// 文件：cone_energy.h
// 功能：统计锥复合地形（TiRT terrain_type = 2）的能量平衡辐射收支（TiRT 移植 T3b，2026-12-06）：
//       13 个面元群（平地 + 12 个锥面方位）各自用平面闭合求短波 / 长波，再按 terrain_energy 的互易交换合成
//       （terrain_energy.flux_weights / prepare_shortwave / prepare_longwave 的复合分支）。
// 主要接口：
//   1. ConeRadiation / buildConeRadiation：一个时次的面元群（局地太阳、局地垄行走向、面元冠层与节点、平面通量权重）
//   2. coneShortwave：短波吸收（每单位组分面积，与 ShortwaveAbsorption 同口径），spectra 为分组后的叶片 / 土壤光谱
//   3. coneLongwave：长波吸收（四组分温度的函数，能量平衡每次迭代调用）
// 约定：冠层在锥面上按面元面积折算（LAI、树冠密度乘 cos β）；只用第一类锥（TiRT terrain_energy 只支持一类）；
//       场景权重（光照土壤份额、光照叶面积）按面元群面积加权后归一到每单位土壤 / 叶面积（引擎能量平衡的口径）。
// ==========================================================================

#pragma once
#include "energy.h"
#include "shortwave.h"
#include "../shared/imaging/physics/radiosity.h"
#include "../shared/imaging/physics/terrain_cones.h"
#include "../shared/imaging/physics/pixel_kernels.h"

#include <array>
#include <optional>
#include <vector>

namespace stream {

// 一个像元时次的锥群辐射几何（2026-12-12 起由单源核 pixel_shortwave.h 求：pxs_conePatches；短波 pxs_coneShortwave，
// 长波 pxs_coneLongwave）：锥形表（与太阳无关，按锥形缓存）、冠层结构与平地 / 锥面节点、面元群（局地太阳、受光、平面通量权重）。
struct ConeRadiation {
    std::vector<double> table;             // 锥形表（PXS_SHAPE_*，coneShapeTable）
    pxd::PxStructure structure{};
    pxd::PxNodes planeNodes{}, facetNodes{};
    pxd::PxsCone cone{};
    double weights[4]{};                   // 场景组分权重（= cone.weights）
};

// 锥形表：与太阳无关的面元群面积、坡度、坡向、天空视角、交换因子（布局见 pixel_shortwave.h PXS_SHAPE_*；每线程按锥形缓存）。
const std::vector<double>& coneShapeTable(const ConeShape& shape);

void buildConeRadiation(ConeRadiation& out, const ConeShape& shape, const CanopyStructure& structure, double lai,
                        const RowHemisphere* rowTable, double sza, double saa);

ShortwaveAbsorption coneShortwave(const ConeRadiation& radiation, const SolarBins& sun, const std::vector<float>& leafRho,
                                  const std::vector<float>& leafTau, const std::vector<float>& soilRho, double globalShortwave,
                                  double diffuseFraction, double sza);

std::array<double, 4> coneLongwave(const ConeRadiation& radiation, double leafEmissivity, double soilEmissivity, double sky,
                                   double tss, double tsh, double tls, double tlh, double sigma = kStefanBoltzmann);

// 能量平衡的长波钩子（EnergySurface::longwave）：coneLongwave 对 [L↓, σTss⁴, σTsh⁴, σTls⁴, σTlh⁴] 是线性的（各面元平面闭合与
// 面元群交换都是线性方程组），每个时次按发射率建一次 4×5 矩阵（5 次完整求解），之后每次迭代只做矩阵乘。发射率变化时自动重建。
// 与逐次完整求解的差在舍入量级（tirt_parity_check 的 "cone eb longwave, linear form" 项）。
// （2026-12-06 删去了无使用者的非线性钩子 ConeLongwave——每次迭代直接调 coneLongwave 的并列实现；coneLongwave 本身保留，
//  线性钩子用它建矩阵，对照程序用它比 TiRT。）
class ConeLongwaveLinear final : public SurfaceLongwave {
public:
    // 借用当前时次的面元辐射数据；调用期间数据须保持有效且不变。
    explicit ConeLongwaveLinear(const ConeRadiation& radiation) : radiation_(&radiation) {}
    // 禁止复制持有外部指针和惰性矩阵缓存的长波算子。
    ConeLongwaveLinear(const ConeLongwaveLinear&) = delete;
    std::array<double, 4> absorbed(double leafEmissivity, double soilEmissivity, double sky, double tss, double tsh, double tls,
                                   double tlh) const override;
    void linearOperator(double leafEmissivity, double soilEmissivity, double out[4][5]) const override;

private:
    void build(double leafEmissivity, double soilEmissivity) const;
    const ConeRadiation* radiation_;
    mutable bool built_ = false;
    mutable double leaf_ = 0.0, soil_ = 0.0;
    mutable double matrix_[4][5]{};
};

// 每单位水平面积的土壤表面积（场景通量的土壤项权重，EnergySurface::soilArea）。
inline double coneSoilArea(const ConeRadiation& radiation) { return radiation.weights[0] + radiation.weights[1]; }

}  // namespace stream
