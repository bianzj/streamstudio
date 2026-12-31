// ==========================================================================
// 文件：pixel_shortwave_check.cpp（目标 stream_pixel_shortwave_check）
// 功能：单源核 pixel_shortwave.h 的 C++ double 实例化与原实现逐位对照（2026-12-12，像元引擎完整 GPU 版本方案步 6）：
//   均质 hom3 ↔ shortwaveComponents<double>；垄行 / 树冠 ↔ structuredShortwaveComponents；
//   统计锥（均质 / 垄行 / 树冠）↔ buildConeRadiation + coneShortwave。随机光谱、LAI（含 0）、短波（含 0）、散射份额、
//   太阳天顶角（含地平线以下）、受光与否、锥形。用法：stream_pixel_shortwave_check [样本数]；退出码 = 不一致项数。
// ==========================================================================
#include "pixeleb/cone_energy.h"
#include "pixeleb/energy_kernels.h"
#include "pixeleb/shortwave.h"
#include "pixeleb/structured_shortwave.h"
#include "tests/stream/reference_record.h"
#include "tests/stream/forcing_fingerprint.h"
#include "pixeleb/forcing/pixel_forcing.h"
#include "shared/physics/shortwave_split.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

using namespace stream;

// 短波分量与长波算子分别计错，避免把不同容差标准混为一谈。
namespace {
int failures = 0;
long long compared = 0;
int operatorOver = 0;
double operatorWorst = 0.0;
stream_check::Reference reference("pixel_shortwave_check");

// 记录基准指纹并逐位比较双精度输出，允许两侧同时为 NaN。
void check(const std::string& what, double expected, double actual, int sample)
{
    ++compared;
    reference.observe(what.c_str(), expected);
    if (std::memcmp(&expected, &actual, sizeof(double)) == 0 || (std::isnan(expected) && std::isnan(actual))) return;
    if (failures < 25) std::printf("mismatch %s sample %d: %.17g vs %.17g\n", what.c_str(), sample, expected, actual);
    ++failures;
}

// 分开检查叶片和土壤的直散辐射、光合有效辐射以及受光比例。
template <class A, class B>
void compareComponents(const std::string& tag, const A& e, const B& a, int sample)
{
    check(tag + ".soilDirect", e.soilDirect, a.soilDirect, sample);
    check(tag + ".leafDirect", e.leafDirect, a.leafDirect, sample);
    check(tag + ".soilDiffuseSun", e.soilDiffuseSun, a.soilDiffuseSun, sample);
    check(tag + ".soilDiffuseShade", e.soilDiffuseShade, a.soilDiffuseShade, sample);
    check(tag + ".leafDiffuseSun", e.leafDiffuseSun, a.leafDiffuseSun, sample);
    check(tag + ".leafDiffuseShade", e.leafDiffuseShade, a.leafDiffuseShade, sample);
    check(tag + ".soilMean", e.soilMean, a.soilMean, sample);
    check(tag + ".leafMean", e.leafMean, a.leafMean, sample);
    check(tag + ".parLeafDirect", e.parLeafDirect, a.parLeafDirect, sample);
    check(tag + ".parLeafDiffuse", e.parLeafDiffuse, a.parLeafDiffuse, sample);
    check(tag + ".parLeafDiffuseSun", e.parLeafDiffuseSun, a.parLeafDiffuseSun, sample);
    check(tag + ".parLeafDiffuseShade", e.parLeafDiffuseShade, a.parLeafDiffuseShade, sample);
    check(tag + ".soilSunlitFraction", e.soilSunlitFraction, a.soilSunlitFraction, sample);
    check(tag + ".laiSunlit", e.laiSunlit, a.laiSunlit, sample);
}
}  // namespace

// 用固定随机序列比较光谱积分、自动微分分量与合成气象驱动。
int main(int argc, char** argv)
{
    const int samples = reference.samples(argc > 1 ? std::atoi(argv[1]) : 2000);
    std::mt19937_64 random(20261214);
    // 从给定区间抽样，沿用固定种子的生成器使两侧获得相同输入。
    const auto pick = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
    // 由同一随机序列按指定概率选择测试分支。
    const auto chance = [&](double p) { return pick(0.0, 1.0) < p; };
    int cones = 0;
    for (int sample = 0; sample < samples; ++sample) {
        // 光谱
        std::vector<float> fesun(2001), fesky(2001);
        for (int k = 0; k < 2001; ++k) { fesun[k] = static_cast<float>(pick(0.1, 2.0)); fesky[k] = static_cast<float>(pick(0.05, 1.5)); }
        const SolarBins bins = makeSolarBins(fesun, fesky, chance(0.5) ? 50 : 100);
        std::vector<float> rho(bins.size()), tau(bins.size()), soil(bins.size());
        for (size_t b = 0; b < bins.size(); ++b) {
            rho[b] = static_cast<float>(pick(-0.05, 0.7));
            tau[b] = static_cast<float>(pick(-0.05, 0.6));
            soil[b] = static_cast<float>(pick(-0.05, 1.05));
        }
        const pxd::PxsSpectra spectra{bins.direct.data(), bins.diffuse.data(), bins.photon.data(), rho.data(), tau.data(), soil.data()};
        const pxd::PxsSun sun = pixelSolarBins(bins);
        const double lai = chance(0.1) ? 0.0 : pick(0.05, 7.0);
        const double global = chance(0.08) ? 0.0 : pick(1.0, 1100.0);
        const double fraction = pick(0.0, 1.0);
        const double sza = chance(0.15) ? pick(90.0, 100.0) : pick(0.0, 89.5);
        const double saa = pick(0.0, 360.0);
        const bool sunlit = chance(0.9);
        // 均质
        {
            const auto e = shortwaveComponents<double, std::vector<float>>(bins, rho, tau, soil, lai, global, fraction, sza, sunlit);
            const auto a = pxd::pxs_components(spectra, sun, false, pxd::PxStructure{}, pxd::PxNodes{}, lai, global, fraction, sza, saa, sunlit);
            compareComponents("hom", e, a, sample);
            check("hom.absorbed", e.absorbed, a.absorbed, sample);
            check("hom.incident", e.incident, a.incident, sample);
        }
        // 均质的 Ad 实例化（同化）：值与全部导数逐位相同；土壤光谱 float（只对 LAI 求导）与 Ad（土壤谱也带导数）。
        {
            const Ad laiAd = Ad::seed(lai, 0);
            std::vector<Ad> soilAd(soil.size());
            for (size_t b = 0; b < soil.size(); ++b) soilAd[b] = Ad::seed(static_cast<double>(soil[b]), 1 + static_cast<int>(b % (kAdSize - 1)));
            const auto e1 = shortwaveComponents<Ad, std::vector<float>>(bins, rho, tau, soil, laiAd, global, fraction, sza, sunlit);
            const auto e2 = shortwaveComponents<Ad, std::vector<Ad>>(bins, rho, tau, soilAd, laiAd, global, fraction, sza, sunlit);
            const pxad::PxsSun sunAd{sun.bins, sun.directTotal, sun.diffuseTotal};
            const pxad::PxsSpectra floatSoil{bins.direct.data(), bins.diffuse.data(), bins.photon.data(), rho.data(), tau.data(), soil.data(), nullptr};
            const pxad::PxsSpectra adSoil{bins.direct.data(), bins.diffuse.data(), bins.photon.data(), rho.data(), tau.data(), nullptr, soilAd.data()};
            const auto a1 = pxad::pxs_homComponents(floatSoil, sunAd, laiAd, global, fraction, sza, sunlit);
            const auto a2 = pxad::pxs_homComponents(adSoil, sunAd, laiAd, global, fraction, sza, sunlit);
            // 用不同字段名核对标量值和各个导数槽。
            const auto compareAd = [&](const std::string& tag, const Ad& x, const Ad& y) {
                check(tag, x.v, y.v, sample);
                for (int k = 0; k < kAdSize; ++k) check(tag + ".d", x.d[k], y.d[k], sample);
            };
            // 把结构体的各个带导数分量交给同一套逐项检查。
            const auto all = [&](const std::string& tag, const auto& x, const auto& y) {
                compareAd(tag + ".soilDirect", x.soilDirect, y.soilDirect);
                compareAd(tag + ".leafDirect", x.leafDirect, y.leafDirect);
                compareAd(tag + ".soilDiffuseSun", x.soilDiffuseSun, y.soilDiffuseSun);
                compareAd(tag + ".soilDiffuseShade", x.soilDiffuseShade, y.soilDiffuseShade);
                compareAd(tag + ".leafDiffuseSun", x.leafDiffuseSun, y.leafDiffuseSun);
                compareAd(tag + ".leafDiffuseShade", x.leafDiffuseShade, y.leafDiffuseShade);
                compareAd(tag + ".soilMean", x.soilMean, y.soilMean);
                compareAd(tag + ".leafMean", x.leafMean, y.leafMean);
                compareAd(tag + ".parLeafDirect", x.parLeafDirect, y.parLeafDirect);
                compareAd(tag + ".parLeafDiffuse", x.parLeafDiffuse, y.parLeafDiffuse);
                compareAd(tag + ".parLeafDiffuseSun", x.parLeafDiffuseSun, y.parLeafDiffuseSun);
                compareAd(tag + ".parLeafDiffuseShade", x.parLeafDiffuseShade, y.parLeafDiffuseShade);
                compareAd(tag + ".soilSunlitFraction", x.soilSunlitFraction, y.soilSunlitFraction);
                compareAd(tag + ".laiSunlit", x.laiSunlit, y.laiSunlit);
                compareAd(tag + ".absorbed", x.absorbed, y.absorbed);
                compareAd(tag + ".incident", x.incident, y.incident);
            };
            all("homAd.floatSoil", e1, a1);
            all("homAd.adSoil", e2, a2);
        }
        // 垄行 / 树冠
        CanopyStructure structure;
        if (chance(0.5)) {
            structure.kind = CanopyKind::Row;
            structure.rowWidth = pick(0.2, 2.0);
            structure.rowBlank = chance(0.1) ? 0.0 : pick(0.1, 2.0);
            structure.rowHeight = pick(0.3, 3.0);
            structure.rowAzimuth = pick(0.0, 180.0);
        } else {
            structure.kind = CanopyKind::Crown;
            structure.crownDensity = chance(0.05) ? 0.0 : pick(0.005, 0.2);
            structure.crownVertical = pick(1.0, 6.0);
            structure.crownHorizontal = pick(0.5, 4.0);
            structure.crownBase = pick(0.5, 8.0);
        }
        const pxd::PxStructure ps = pixelStructure(structure);
        {
            const CanopyNodes nodes = structuredNodes(structure, lai, nullptr);
            const pxd::PxNodes pn = pxd::px_structuredNodesExact(ps, lai);
            const auto e = structuredShortwaveComponents(bins, rho, tau, soil, structure, nodes, lai, global, fraction, sza, saa, sunlit);
            const auto a = pxd::pxs_components(spectra, sun, true, ps, pn, lai, global, fraction, sza, saa, sunlit);
            compareComponents("structured", e, a, sample);
            check("structured.absorbed", e.absorbed, a.absorbed, sample);
            check("structured.incident", e.incident, a.incident, sample);
        }
        // 统计锥：均质 / 结构化冠层各一半；锥形随机（含无锥）
        {
            const ConeShape shape{chance(0.05) ? 0.0 : pick(2.0, 60.0), pick(2.0, 30.0), chance(0.05) ? 0.0 : pick(0.0001, 0.002)};
            const double occupied = shape.density * kPi * shape.radius * shape.radius;
            if (occupied >= 0.9) continue;
            const CanopyStructure used = chance(0.4) ? CanopyStructure{} : structure;
            ConeRadiation radiation;
            buildConeRadiation(radiation, shape, used, lai, nullptr, sza, saa);
            const ShortwaveAbsorption e = coneShortwave(radiation, bins, rho, tau, soil, global, fraction, sza);
            const std::vector<double> table = packConeShapeTable(shape);
            const pxd::PxStructure pu = pixelStructure(used);
            const bool compoundShape = table[PXS_SHAPE_COMPOUND] != 0.0;
            const double cb = compoundShape ? std::cos(table[PXS_SHAPE_SLOPE + 1] * (kPi / 180.0)) : 1.0;
            pxd::PxStructure facet = pu;
            if (facet.kind == 2) facet.crownDensity *= cb;
            const bool structuredCanopy = used.kind != CanopyKind::Homogeneous;
            const pxd::PxNodes planeNodes = structuredCanopy ? pxd::px_structuredNodesExact(pu, lai) : pxd::PxNodes{};
            const pxd::PxNodes facetNodes = structuredCanopy ? pxd::px_structuredNodesExact(facet, lai * cb) : pxd::PxNodes{};
            const pxd::PxsCone cone = pxd::pxs_conePatches(table.data(), pu, planeNodes, facetNodes, lai, sza, saa);
            const pxd::PxsConeShortwave a = pxd::pxs_coneShortwave(spectra, table.data(), sun, cone, pu, planeNodes, facetNodes, global, fraction, sza);
            for (int k = 0; k < 4; ++k) check("cone.weights", radiation.weights[k], cone.weights[k], sample);
            for (int k = 0; k < radiation.cone.count; ++k) {
                check("cone.direct", radiation.cone.direct[k], cone.direct[k], sample);
                check("cone.visibility", radiation.cone.visibility[k], cone.visibility[k], sample);
                check("cone.zenith", radiation.cone.zenith[k], cone.zenith[k], sample);
                for (int c = 0; c < 4; ++c) check("cone.full", radiation.cone.full[k][c], cone.full[k][c], sample);
            }
            compareComponents("cone", e, a, sample);
            check("cone.albedo", e.albedo, a.albedo, sample);
            // 长波 4×5 算子：单源核以 σT⁴ 为输入直接求，与 coneLongwave（σ = 1、单位温度）只差舍入。
            {
                const double el = pick(0.9, 0.99), es = pick(0.85, 0.98);
                double expected[4][5], actual[4][5];
                coneLongwaveOperator(radiation, el, es, expected);
                for (int c = 0; c < 4; ++c)
                    for (int k = 0; k < 5; ++k) reference.observe("cone.longwaveOperator", expected[c][k]);
                pxd::pxs_coneLongwaveOperator(table.data(), cone, pu, planeNodes, facetNodes, el, es, actual);
                for (int c = 0; c < 4; ++c)
                    for (int k = 0; k < 5; ++k) {
                        const double difference = std::abs(expected[c][k] - actual[c][k]) / (1.0 + std::abs(expected[c][k]));
                        operatorWorst = std::max(operatorWorst, difference);
                        if (!(difference <= 1e-10)) {
                            if (operatorOver < 10)
                                std::printf("operator over: sample %d [%d][%d] %.17g vs %.17g\n", sample, c, k, expected[c][k], actual[c][k]);
                            ++operatorOver;
                        }
                    }
            }
            // 只进指纹（2026-12-12，统计锥 CPU 去重前记录）：任意温度的 coneLongwave（引擎 σ 与 TiRT σ）、ConeLongwaveLinear 的矩阵与
            // 吸收、土壤面积比；垄行带半球查找表（PixelEB 的用法）的短波与长波。
            {
                const double el = pick(0.9, 0.99), es = pick(0.85, 0.98), sky = pick(150.0, 450.0);
                const double t[4] = {pick(260.0, 330.0), pick(260.0, 320.0), pick(260.0, 320.0), pick(260.0, 315.0)};
                const auto lw = coneLongwave(radiation, el, es, sky, t[0], t[1], t[2], t[3]);
                const auto lwTirt = coneLongwave(radiation, el, es, sky, t[0], t[1], t[2], t[3], 5.67e-8);
                for (int k = 0; k < 4; ++k) {
                    reference.observe("cone.longwave", lw[k]);
                    reference.observe("cone.longwave.tirt", lwTirt[k]);
                }
                const ConeLongwaveLinear linear(radiation);
                double matrix[4][5];
                linear.linearOperator(el, es, matrix);
                for (int c = 0; c < 4; ++c)
                    for (int k = 0; k < 5; ++k) reference.observe("cone.linearOperator", matrix[c][k]);
                const auto applied = linear.absorbed(el, es, sky, t[0], t[1], t[2], t[3]);
                for (int k = 0; k < 4; ++k) reference.observe("cone.linear.absorbed", applied[k]);
                reference.observe("cone.soilArea", coneSoilArea(radiation));
                if (used.kind == CanopyKind::Row && sample % 10 == 0) {
                    RowHemisphere rows;
                    rows.build(used);
                    ConeRadiation tabled;
                    buildConeRadiation(tabled, shape, used, lai, &rows, sza, saa);
                    const ShortwaveAbsorption ts = coneShortwave(tabled, bins, rho, tau, soil, global, fraction, sza);
                    for (const double v : {ts.soilDirect, ts.leafDirect, ts.soilDiffuseSun, ts.soilDiffuseShade, ts.leafDiffuseSun,
                                           ts.leafDiffuseShade, ts.soilMean, ts.leafMean, ts.parLeafDirect, ts.parLeafDiffuse,
                                           ts.parLeafDiffuseSun, ts.parLeafDiffuseShade, ts.soilSunlitFraction, ts.laiSunlit, ts.albedo,
                                           ts.diffuseFraction})
                        reference.observe("cone.table.shortwave", v);
                    const auto tl = coneLongwave(tabled, el, es, sky, t[0], t[1], t[2], t[3]);
                    for (int k = 0; k < 4; ++k) reference.observe("cone.table.longwave", tl[k]);
                }
                reference.observe("cone.diffuseFraction", e.diffuseFraction);
            }
            ++cones;
        }
        if (failures > 100) break;
    }
    std::printf("pixel shortwave check: %d samples (%d cone), %lld comparisons, %d mismatches\n", samples, cones, compared, failures);
    // ---- 气象强迫与直散分配（2026-12-12，强迫与短波拆分改为单源核前记录指纹）：假强迫源上的 PixelForcing（at、两种短波插值、
    // 长波、坡面短波），请求 / 允许的漫射份额（含 DNI 上限）、NOAA 近似太阳位置、Spencer 日地距离。
    {
        const stream_check::FakeForcing source;
        std::vector<float> flatSun(2001, 1.0f), flatSky(2001, 0.5f);
        const SolarBins bins = makeSolarBins(flatSun, flatSky, 100);
        for (int sample = 0; sample < samples; ++sample) {
            const double latitude = pick(-60.0, 70.0), longitude = pick(-179.0, 179.0);
            const double shift = sample % 7 == 0 ? 0.0 : pick(-300.0, 2500.0);
            const double slope = sample % 3 == 0 ? 0.0 : pick(0.5, 45.0), aspect = pick(0.0, 360.0);
            const double diffuse = sample % 4 == 0 ? -1.0 : pick(0.0, 1.0);
            const PixelForcing forcing(source, latitude, longitude, shift, slope, aspect, diffuse);
            const double time = pick(1.5e9, 1.6e9);
            const Forcing f = forcing.at(time);
            for (const double v : {f.ta, f.ea, f.p, f.wind, f.shortwave, f.longwave}) reference.observe("forcing.at", v);
            const double sza = sample % 9 == 0 ? pick(90.0, 100.0) : pick(0.0, 89.5), saa = pick(0.0, 360.0);
            const int doy = sample % 11 == 0 ? 0 : 1 + static_cast<int>(pick(0.0, 366.0));
            const bool enforce = sample % 5 != 0;
            for (const SurfaceShortwave s : {forcing.surfaceShortwave(time, sza, doy, enforce, saa), forcing.surfaceShortwave(time, sza, doy, enforce)}) {
                for (const double v : {s.horizontal, s.horizontalDiffuseFraction, s.global, s.diffuseShare, s.cosIncidence})
                    reference.observe("forcing.surfaceShortwave", v);
                reference.observe("forcing.surfaceShortwave.flags", (s.limited ? 1.0 : 0.0) + (s.tilted ? 2.0 : 0.0));
            }
            reference.observe("forcing.temperature", forcing.temperature("t2m", time));
            const double global = sample % 13 == 0 ? 0.0 : pick(0.0, 1100.0);
            reference.observe("diffuse.requested", requestedDiffuseFraction(global, sza, diffuse, doy));
            reference.observe("diffuse.requested3", requestedDiffuseFraction(global, sza, diffuse));
            double limit = 0.0;
            reference.observe("diffuse.admissible", admissibleDiffuseFraction(global, sza, doy, diffuse, enforce, &limit));
            reference.observe("diffuse.limit", limit);
            reference.observe("noaa.cos", approximateCosZenith(latitude, longitude, time));
            reference.observe("noaa.azimuth", approximateSunAzimuth(latitude, longitude, time));
            reference.observe("spencer", shortwave_split::eccentricityFactor(doy));
            const ShortwaveAbsorption diag = absorbShortwave(bins, OpticalSpectra{}, pick(0.0, 6.0), global, sza, doy, diffuse, enforce,
                                                             sample % 6 != 0);
            for (const double v : {diag.diffuseFraction, diag.diffuseFractionRequested, diag.directNormal, diag.directNormalLimit,
                                   diag.clearnessIndex, diag.partitionLimited ? 1.0 : 0.0})
                reference.observe("absorbShortwave.diagnostics", v);
        }
    }
    std::printf("cone longwave operator: worst relative difference %.3g, over 1e-10: %d\n", operatorWorst, operatorOver);
    return failures + operatorOver + reference.finish();
}
