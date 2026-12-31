// ==========================================================================
// 文件：structured_shortwave.cpp
// 功能：垄行与离散树冠的能量平衡短波吸收（声明与约定见 structured_shortwave.h）。
// 步骤（与 TiRT tirteb_radiation._plane_prepare_shortwave 逐句对应；2026-12-12 起实现在单源核 pixel_shortwave.h）：
//   1. 节点布局 structuredLayout：单位光束首先到达各节点的份额、光照土壤面积、光照叶面积；
//   2. 光束到达 = 从上方到达各节点的 beam；天空到达按逃逸 × 容量分配；
//   3. 逐光谱组：叶片 ρ/τ、土壤反射率，两组到达共用一个系统矩阵求全阶吸收；
//      直射项 = 光束的直接吸收（按光照面积平均），漫射项 = 光束散射部分 + 天空全阶吸收（按光照 / 阴影面积平均）；
//   4. PAR 组再乘光量子系数。
// ==========================================================================

#include "structured_shortwave.h"
#include "../shared/imaging/physics/pixel_kernels.h"

#include <algorithm>
#include <cmath>

namespace stream {

// 将垄行或离散树冠的节点和光谱传给共享短波核，求光照与阴影组分的吸收量。
ShortwaveComponentsT<double> structuredShortwaveComponents(const SolarBins& sun, const std::vector<float>& leafReflectance,
                                                           const std::vector<float>& leafTransmittance,
                                                           const std::vector<float>& soilReflectance,
                                                           const CanopyStructure& structure, const CanopyNodes& nodes,
                                                           double lai, double globalShortwave, double diffuseFraction,
                                                           double szaDeg, double saaDeg, bool sunlit)
{
    // 2026-12-12：实现在单源核 pixel_shortwave.h（pxs_components 的垄行 / 树冠分支；LAI = 0 或节点不足时与均质相同），
    // GPU 前置核用同一份源码。原实现已删除，pixel_shortwave_check 按删除前的指纹核对逐位不变。
    const pxd::PxsSpectra spectra{sun.direct.data(), sun.diffuse.data(), sun.photon.data(), leafReflectance.data(),
                                  leafTransmittance.data(), soilReflectance.data()};
    const pxd::PxsSun bins{static_cast<int>(sun.size()), sun.directTotal, sun.diffuseTotal};
    const pxd::PxsComponents c = pxd::pxs_components(spectra, bins, true, pixelStructure(structure), pixelNodes(nodes), lai, globalShortwave,
                                                     diffuseFraction, szaDeg, saaDeg, sunlit);
    ShortwaveComponentsT<double> out;
    out.soilDirect = c.soilDirect;
    out.leafDirect = c.leafDirect;
    out.soilDiffuseSun = c.soilDiffuseSun;
    out.soilDiffuseShade = c.soilDiffuseShade;
    out.leafDiffuseSun = c.leafDiffuseSun;
    out.leafDiffuseShade = c.leafDiffuseShade;
    out.soilMean = c.soilMean;
    out.leafMean = c.leafMean;
    out.parLeafDirect = c.parLeafDirect;
    out.parLeafDiffuse = c.parLeafDiffuse;
    out.parLeafDiffuseSun = c.parLeafDiffuseSun;
    out.parLeafDiffuseShade = c.parLeafDiffuseShade;
    out.soilSunlitFraction = c.soilSunlitFraction;
    out.laiSunlit = c.laiSunlit;
    out.absorbed = c.absorbed;
    out.incident = c.incident;
    return out;
}

// 复用均质路径的短波分配诊断，再以结构冠层计算的吸收量填充结果。
ShortwaveAbsorption absorbShortwaveStructured(const SolarBins& sun, const OpticalSpectra& spectra,
                                              const CanopyStructure& structure, const CanopyNodes& nodes, double lai,
                                              double globalShortwave, double szaDeg, double saaDeg, int dayOfYear,
                                              double requestedFraction, bool enforceLimit, bool sunlit)
{
    // 诊断量（漫射份额、DNI 上限、晴空指数等）与均质冠层完全相同：不给光谱时 absorbShortwave 只算这些。
    ShortwaveAbsorption result = absorbShortwave(sun, OpticalSpectra{}, lai, globalShortwave, szaDeg, dayOfYear,
                                                 requestedFraction, enforceLimit, sunlit);
    if (globalShortwave <= 0.0 || sun.size() == 0) return result;
    if (!spectra.leafReflectance || !spectra.leafTransmittance || !spectra.soilReflectance) return result;
    if (!(sun.directTotal > 0.0) || !(sun.diffuseTotal > 0.0)) return result;
    const ShortwaveComponentsT<double> parts = structuredShortwaveComponents(
        sun, *spectra.leafReflectance, *spectra.leafTransmittance, *spectra.soilReflectance, structure, nodes, lai,
        globalShortwave, result.diffuseFraction, szaDeg, saaDeg, sunlit);
    result.soilDirect = parts.soilDirect;
    result.leafDirect = parts.leafDirect;
    result.soilDiffuseSun = parts.soilDiffuseSun;
    result.soilDiffuseShade = parts.soilDiffuseShade;
    result.leafDiffuseSun = parts.leafDiffuseSun;
    result.leafDiffuseShade = parts.leafDiffuseShade;
    result.soilMean = parts.soilMean;
    result.leafMean = parts.leafMean;
    result.parLeafDirect = parts.parLeafDirect;
    result.parLeafDiffuse = parts.parLeafDiffuse;
    result.parLeafDiffuseSun = parts.parLeafDiffuseSun;
    result.parLeafDiffuseShade = parts.parLeafDiffuseShade;
    result.soilSunlitFraction = parts.soilSunlitFraction;
    result.laiSunlit = parts.laiSunlit;
    result.albedo = parts.incident > 0.0 ? 1.0 - parts.absorbed / parts.incident : 0.0;
    return result;
}

}  // namespace stream
