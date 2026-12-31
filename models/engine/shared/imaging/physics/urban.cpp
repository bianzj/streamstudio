// ==========================================================================
// 文件：urban.cpp
// 功能：城市光学与热红外（声明与约定见 urban.h）。
// 2026-12-12（像元引擎完整 GPU 版本）：实现都在单源核 shared/shader/stream/pixel_urban.h（视角因子、几何光学一次项、
//   街道-墙面辐射度、冠层散射与逃逸反照率、8 组分发射率、方向反射率；与 TiRT optical_urban / urban_radiosity / urban_veg
//   逐句对应），GPU 成像核用同一份源码；本文件只做 UrbanBuilding / UrbanCanopy / UrbanExchange 与单源核结构之间的换算。
//   原实现已删除；tests/stream/pixel_kernel_check 按删除前记录的指纹核对逐位不变，tirt_parity_check 与 TiRT 参考值对照。
// 约定：TiRT 抛异常的几何（屋顶覆盖 >= 1、视角因子不守恒）在这里返回 NaN / ok = false，由调用方降级。
// ==========================================================================

#include "urban.h"
#include "pixel_kernels.h"

#include <cmath>

namespace stream {
namespace {

// 从单源核结果恢复天空视因子和城市节点交换矩阵。
UrbanExchange fromKernel(const pxd::PxExchange& p)
{
    UrbanExchange e;
    for (int i = 0; i < 5; ++i) {
        e.sky[i] = p.sky[i];
        for (int j = 0; j < 5; ++j) e.matrix[i][j] = p.matrix[i][j];
    }
    for (int k = 0; k < 4; ++k) e.wallAreas[k] = p.wallAreas[k];
    e.ok = p.ok;
    return e;
}

}  // namespace

// 按城市核约定检查尺寸、密度与屋顶覆盖率。
bool UrbanBuilding::valid() const { return pxd::px_buildingValid(pixelBuilding(*this)); }

// 判断街道层是否存在可参与辐射交换的冠层。
bool UrbanCanopy::present() const { return pxd::px_urbanCanopyPresent(pixelUrbanCanopy(*this)); }

// 根据建筑几何与辐射源高度计算街道和墙面的交换系数。
UrbanExchange urbanWallExchange(const UrbanBuilding& b, double sourceHeight)
{
    return fromKernel(pxd::px_urbanWallExchange(pixelBuilding(b), sourceHeight));
}

// 计算直射光照下冠层向上逃逸的短波比例。
double canopyBeamAlbedo(const UrbanCanopy& c, double rho, double tau, double soil, double sza, double saa)
{
    return pxd::px_canopyBeamAlbedo(pixelUrbanCanopy(c), rho, tau, soil, sza, saa);
}

// 计算天空漫射照明下的冠层反照率。
double canopySkyAlbedo(const UrbanCanopy& c, double rho, double tau, double soil)
{
    return pxd::px_canopySkyAlbedo(pixelUrbanCanopy(c), rho, tau, soil);
}

// 复用可选的墙面交换缓存，计算城市八组分热辐射权重。
std::array<double, 8> urbanThermalWeights(const UrbanBuilding& b, const UrbanCanopy& c, double el, double es, double ew,
                                          double er, double vza, double vaa, double sza, double saa,
                                          const UrbanExchange* cached)
{
    std::array<double, 8> result{};
    const pxd::PxExchange exchange = cached ? pixelExchange(*cached) : pxd::PxExchange{};
    pxd::px_urbanThermalWeights(pixelBuilding(b), pixelUrbanCanopy(c), el, es, ew, er, vza, vaa, sza, saa, exchange, cached != nullptr,
                                result.data());
    return result;
}

// 结合街道、墙面、屋顶和冠层贡献计算城市方向反射率。
double urbanReflectance(const UrbanBuilding& b, const UrbanCanopy& c, double rhoRoof, double rhoWall, double rhoStreet,
                        double rhoLeaf, double tauLeaf, double vza, double vaa, double sza, double saa, double diffuse,
                        bool sunlit, const UrbanExchange* cached)
{
    const pxd::PxExchange exchange = cached ? pixelExchange(*cached) : pxd::PxExchange{};
    return pxd::px_urbanReflectance(pixelBuilding(b), pixelUrbanCanopy(c), rhoRoof, rhoWall, rhoStreet, rhoLeaf, tauLeaf, vza, vaa, sza,
                                    saa, diffuse, sunlit, exchange, cached != nullptr);
}

}  // namespace stream
