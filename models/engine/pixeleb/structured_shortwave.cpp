// ==========================================================================
// 文件：structured_shortwave.cpp
// 功能：垄行与离散树冠的能量平衡短波吸收（声明与约定见 structured_shortwave.h）。
// 步骤（与 TiRT tirteb_radiation._plane_prepare_shortwave 逐句对应）：
//   1. 节点布局 structuredLayout：单位光束首先到达各节点的份额、光照土壤面积、光照叶面积；
//   2. 光束到达 = 从上方到达各节点的 beam；天空到达按逃逸 × 容量分配；
//   3. 逐光谱组：叶片 ρ/τ、土壤反射率，两组到达共用一个系统矩阵求全阶吸收；
//      直射项 = 光束的直接吸收（按光照面积平均），漫射项 = 光束散射部分 + 天空全阶吸收（按光照 / 阴影面积平均）；
//   4. PAR 组再乘光量子系数。
// ==========================================================================

#include "structured_shortwave.h"

#include <algorithm>
#include <cmath>

namespace stream {

ShortwaveComponentsT<double> structuredShortwaveComponents(const SolarBins& sun, const std::vector<float>& leafReflectance,
                                                           const std::vector<float>& leafTransmittance,
                                                           const std::vector<float>& soilReflectance,
                                                           const CanopyStructure& structure, const CanopyNodes& nodes,
                                                           double lai, double globalShortwave, double diffuseFraction,
                                                           double szaDeg, double saaDeg, bool sunlit)
{
    ShortwaveComponentsT<double> out;
    if (!(globalShortwave > 0.0) || sun.size() == 0 || !(sun.directTotal > 0.0) || !(sun.diffuseTotal > 0.0)) return out;
    // 裸地（LAI = 0）没有节点：与均质冠层完全相同，直接用原实现。
    if (!(lai > 0.0) || nodes.count < 2)
        return shortwaveComponents<double, std::vector<float>>(sun, leafReflectance, leafTransmittance, soilReflectance, lai,
                                                               globalShortwave, diffuseFraction, szaDeg, sunlit);
    const bool lit = sunlit && szaDeg < 90.0;
    if (!lit) diffuseFraction = 1.0;
    const double directScale = globalShortwave * (1.0 - diffuseFraction) / sun.directTotal;
    const double diffuseScale = globalShortwave * diffuseFraction / sun.diffuseTotal;

    const StructuredLayout layout = structuredLayout(structure, nodes, lai, szaDeg, saaDeg, lit);
    double beamArrivals[2 * kStructuredNodes]{}, skyArrivals[2 * kStructuredNodes]{};
    for (int node = 0; node < nodes.count; ++node) beamArrivals[2 * node + 1] = layout.beam[node];
    structuredSkyArrivals(nodes, skyArrivals);
    out.soilSunlitFraction = layout.soilSunlit;
    out.laiSunlit = layout.laiSunlit;

    double incident = 0.0;
    for (size_t bin = 0; bin < sun.size(); ++bin) {
        const double esun = lit ? directScale * sun.direct[bin] : 0.0;
        const double esky = diffuseScale * sun.diffuse[bin];
        const double rho = std::clamp(static_cast<double>(leafReflectance[bin]), 0.0, 1.0);
        const double tau = std::min(std::clamp(static_cast<double>(leafTransmittance[bin]), 0.0, 1.0), 1.0 - rho);
        const double soil = std::clamp(static_cast<double>(soilReflectance[bin]), 0.0, 1.0);
        double beamFirst[kStructuredNodes]{}, beamTotal[kStructuredNodes]{}, skyFirst[kStructuredNodes]{}, skyTotal[kStructuredNodes]{};
        structuredAbsorbedPair(nodes, soil, rho, tau, beamArrivals, skyArrivals, beamFirst, beamTotal, skyFirst, skyTotal);
        double diffuse[kStructuredNodes]{};
        double directSoil = 0.0, directLeaf = 0.0, soilSum = 0.0, leafSum = 0.0;
        for (int node = 0; node < nodes.count; ++node) {
            const double direct = esun * beamFirst[node];
            diffuse[node] = esun * beamTotal[node] + esky * (skyFirst[node] + skyTotal[node]);
            out.absorbed += direct + diffuse[node];
            if (nodes.soil[node]) { directSoil += direct; soilSum += diffuse[node]; }
            else { directLeaf += direct; leafSum += diffuse[node]; }
        }
        incident += esun + esky;
        const double leafDirectBand = layout.laiSunlit > 1e-12 ? directLeaf / layout.laiSunlit : 0.0;
        out.soilDirect += layout.soilSunlit > 1e-12 ? directSoil / layout.soilSunlit : 0.0;
        out.leafDirect += leafDirectBand;
        double soilSun, soilShade, leafSun, leafShade;
        structuredComponentMeans(nodes, layout, diffuse, true, soilSun, soilShade);
        structuredComponentMeans(nodes, layout, diffuse, false, leafSun, leafShade);
        out.soilDiffuseSun += soilSun;
        out.soilDiffuseShade += soilShade;
        out.leafDiffuseSun += leafSun;
        out.leafDiffuseShade += leafShade;
        const double soilMean = layout.soilTotal > 0.0 ? soilSum / layout.soilTotal : 0.0;
        const double leafMean = layout.leafTotal > 0.0 ? leafSum / layout.leafTotal : 0.0;
        out.soilMean += soilMean;
        out.leafMean += leafMean;
        const double photons = sun.photon[bin];
        if (photons > 0.0) {
            out.parLeafDirect += leafDirectBand * photons;
            out.parLeafDiffuse += leafMean * photons;
            out.parLeafDiffuseSun += leafSun * photons;
            out.parLeafDiffuseShade += leafShade * photons;
        }
    }
    out.incident = incident;
    return out;
}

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
