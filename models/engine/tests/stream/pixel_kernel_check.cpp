// ==========================================================================
// 文件：pixel_kernel_check.cpp
// 功能：像元单源核（shared/shader/stream/pixel_canopy.h，经 physics/pixel_kernels.h 实例化）与原 C++ 实现的逐位对照
//   （2026-12-11，像元引擎完整 GPU 版本 步 1）。pxd（double）必须与 canopy.cpp / radiosity.cpp / thermal_view.cpp 的
//   double 结果逐位相同；pxad（Ad）的值与 8 个导数必须与原模板的 Ad 实例化逐位相同。
// 运行：stream_pixel_kernel_check [样本数，缺省 200000]；退出码 = 不一致的项数。
// ==========================================================================
#include "shared/imaging/physics/canopy.h"
#include "shared/imaging/physics/pixel_kernels.h"
#include "shared/imaging/physics/radiosity.h"
#include "shared/imaging/physics/soil_emissivity.h"
#include "shared/imaging/physics/spa.h"
#include "shared/imaging/physics/terrain_cones.h"
#include "shared/imaging/physics/urban.h"
#include "shared/imaging/thermal_view.h"
#include "tests/stream/reference_record.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

using namespace stream;

// 将位级比较、差异统计和参考指纹封装在测试程序内。
namespace {

int failures = 0;
int reported = 0;
// CPU 侧输出的指纹（原实现删除、改调单源核后，仍按删除前记录的指纹核对，见 reference_record.h）。
stream_check::Reference reference("pixel_kernel_check");

// 两个 NaN 视为相同，其余结果按双精度位型比较。
bool same(double a, double b)
{
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// 写入基准值指纹并统计差异，仅打印最早的二十项。
void check(const char* what, double expected, double actual, int sample)
{
    reference.observe(what, expected);
    if (same(expected, actual)) return;
    ++failures;
    if (reported++ < 20) std::printf("MISMATCH %s sample %d: expected %.17g got %.17g\n", what, sample, expected, actual);
}

// 将函数值和每个导数分量分别作为独立的具名比较项。
void checkAd(const char* what, const Ad& expected, const Ad& actual, int sample)
{
    check(what, expected.v, actual.v, sample);
    for (int i = 0; i < kAdSize; ++i) {
        const std::string name = std::string(what) + ".d" + std::to_string(i);
        check(name.c_str(), expected.d[i], actual.d[i], sample);
    }
}

}  // namespace

// 按参考模式确定样本数，再用固定随机序列对照像元核及其导数。
int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // 崩溃时也能看到已打印的内容
    const int samples = reference.samples(argc > 1 ? std::atoi(argv[1]) : 200000);
    std::mt19937_64 rng(20261211);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    // 从给定区间抽样，沿用固定种子的生成器使两侧获得相同输入。
    const auto pick = [&](double lo, double hi) { return lo + (hi - lo) * unit(rng); };
    for (int s = 0; s < samples; ++s) {
        // 输入：含边界（LAI = 0、热点 0、太阳在地平线以下、天底观测、方位 0/180）。
        const int edge = s % 17;
        const double lai = edge == 0 ? 0.0 : edge == 1 ? 1e-11 : pick(0.0, 10.0);
        const double hotspot = edge == 2 ? 0.0 : pick(0.0, 0.6);
        const double sza = edge == 3 ? 92.0 : edge == 4 ? 0.0 : pick(0.0, 95.0);
        const double vza = edge == 5 ? 0.0 : edge == 6 ? 89.95 : pick(0.0, 89.9);
        const double saa = pick(0.0, 360.0);
        const double vaa = edge == 7 ? saa : edge == 8 ? saa + 180.0 : pick(-90.0, 450.0);
        const double raa = std::abs(std::fmod(vaa - saa, 360.0));
        const double leafR = pick(0.01, 0.6), leafT = pick(0.0, 0.6 - leafR + 0.01);
        const double soilR = pick(0.02, 0.5), diffuse = edge == 9 ? 0.0 : edge == 10 ? 1.0 : pick(0.0, 1.0);
        const double leafE = pick(0.9, 1.0), soilE = pick(0.85, 1.0), moisture = edge == 11 ? NAN : pick(-0.1, 60.0);
        const bool sunlit = (s % 3) != 0;

        // double：四组分、hom3、热红外散射、权重、反射率、土壤发射率。
        const FourFractions f0 = canopyFractions(lai, hotspot, sza, vza, raa);
        const pxd::PxFour f1 = pxd::px_canopyFractions(lai, hotspot, sza, vza, raa);
        check("fractions.soilSun", f0.soilSun, f1.soilSun, s);
        check("fractions.soilShade", f0.soilShade, f1.soilShade, s);
        check("fractions.leafSun", f0.leafSun, f1.leafSun, s);
        check("fractions.leafShade", f0.leafShade, f1.leafShade, s);

        const HomCanopy h0(lai);
        const pxd::PxHom h1 = pxd::px_homBuild(lai);
        for (int n = 0; n < kHomNodes; ++n) {
            check("hom.capacity", h0.capacity[n], h1.capacity[n], s);
            check("hom.escape", h0.escape[n], h1.escape[n], s);
        }
        for (int a = 0; a < kHomStates; ++a)
            for (int b = 0; b < 2 * kHomNodes; ++b) check("hom.arrive", h0.arrive[a][b], h1.arrive[a][b], s);

        const ThermalScatter t0 = homThermalScatter<double>(h0, leafE, soilE, vza, sza);
        const pxd::PxFour t1 = pxd::px_homThermalScatter(h1, leafE, soilE, vza, sza);
        check("scatter.soilSun", t0.soilSun, t1.soilSun, s);
        check("scatter.leafShade", t0.leafShade, t1.leafShade, s);

        const auto w0 = thermalWeights(h0, lai, hotspot, sza, vza, vaa - saa, leafE, soilE);
        const pxd::PxFour w1 = pxd::px_thermalWeights(h1, lai, hotspot, sza, vza, vaa - saa, leafE, soilE);
        check("weights.0", w0[0], w1.soilSun, s);
        check("weights.1", w0[1], w1.soilShade, s);
        check("weights.2", w0[2], w1.leafSun, s);
        check("weights.3", w0[3], w1.leafShade, s);

        const double r0 = canopyReflectance(lai, hotspot, sza, saa, vza, vaa, leafR, leafT, soilR, diffuse, sunlit);
        const double r1 = pxd::px_canopyReflectance(lai, hotspot, sza, saa, vza, vaa, leafR, leafT, soilR, diffuse, sunlit);
        check("reflectance", r0, r1, s);

        check("soilEmissivity", soilEmissivityAtMoisture(soilE, s % 2 ? -1.0 : 0.99, moisture),
              pxd::px_soilEmissivityAtMoisture(soilE, s % 2 ? -1.0 : 0.99, moisture), s);

        // 局地几何（单坡 / 面元，或平地）与完整热红外观测（thermalPixel，均质冠层、无 Hapke 表）。
        {
            const bool tilted = (s % 5) != 0;
            std::vector<float> slopeField{static_cast<float>(pick(0.0, 60.0))}, aspectField{static_cast<float>(pick(0.0, 360.0))};
            TerrainFields terrain;
            if (tilted) { terrain.mode = TerrainRadiation::Single; terrain.slope = &slopeField; terrain.aspect = &aspectField; }
            ThermalScene scene;
            scene.hotspot = hotspot;
            scene.leafEmissivity = leafE;
            scene.soilFixed = soilE;
            scene.soilWet = s % 2 ? -1.0 : 0.99;
            scene.soil = (s % 7) != 0;
            scene.reference = (s % 6) != 0;
            scene.skyTemperature = edge == 12 ? NAN : pick(200.0, 290.0);
            const bool visible0 = thermalSceneAt(terrain, 0, sza, saa, vza, vaa, scene);
            pxd::PxLocalView local;
            const bool visible1 = pxd::px_localView(tilted ? slopeField[0] : NAN, tilted ? aspectField[0] : NAN, sza, saa, vza, vaa, local);
            check("geometry.visible", visible0 ? 1.0 : 0.0, visible1 ? 1.0 : 0.0, s);
            if (visible0 && visible1) {
                check("geometry.sza", scene.thermalSza, local.sza, s);
                check("geometry.view", scene.thermalView, local.view, s);
                const double relative0 = std::isfinite(scene.thermalRelative) ? scene.thermalRelative : std::fmod(scene.vaa - scene.saa, 360.0);
                check("geometry.relative", relative0, local.relative, s);
                const std::array<double, 4> temps{edge == 13 ? NAN : pick(270.0, 330.0), pick(270.0, 320.0), pick(270.0, 320.0), pick(270.0, 315.0)};
                const std::vector<double> wavelengths{3.9, 8.6, 10.9, 12.0};
                std::vector<double> bt0, st0;
                const bool ok0 = thermalPixel<double>(scene, temps, lai, moisture, wavelengths, bt0, st0);
                // 单源核路径（与 GPU 着色器相同的组合方式）。
                const double soilMoist = scene.soil ? pxd::px_soilEmissivityAtMoisture(scene.soilFixed, scene.soilWet, moisture) : scene.soilFixed;
                const pxd::PxHom nodes = pxd::px_homBuild(lai);
                const pxd::PxFour parts = pxd::px_canopyFractions(lai, hotspot, local.sza, local.view, std::abs(local.relative));
                const pxd::PxFour w = pxd::px_thermalWeightsFromParts(parts, nodes, lai, local.sza, local.view, leafE, soilMoist);
                const pxd::PxFour wf = scene.reference
                    ? pxd::px_thermalWeightsFromParts(parts, nodes, lai, local.sza, local.view, leafE, scene.soilFixed) : w;
                const pxd::PxFour t{temps[0], temps[1], temps[2], temps[3]};
                const pxd::PxThermalPrep prep = pxd::px_thermalPrepare(w, wf, t);
                bool ok1 = prep.ok;
                std::vector<double> bt1(wavelengths.size()), st1(wavelengths.size());
                for (size_t b = 0; ok1 && b < wavelengths.size(); ++b) {
                    const double sky = std::isfinite(scene.skyTemperature) && scene.skyTemperature > 0.0
                        ? pxd::px_planck(scene.skyTemperature, wavelengths[b]) : 0.0;
                    ok1 = pxd::px_thermalBand(w, t, prep, wavelengths[b], sky, bt1[b], st1[b]);
                }
                check("thermal.ok", ok0 ? 1.0 : 0.0, ok1 ? 1.0 : 0.0, s);
                if (ok0 && ok1)
                    for (size_t b = 0; b < wavelengths.size(); ++b) {
                        check("thermal.brightness", bt0[b], bt1[b], s);
                        check("thermal.surface", st0[b], st1[b], s);
                    }
            }
        }

        // Ad：同化用的实例化（LAI、土壤反射率/发射率、含水量各一个导数方向）。
        if (s % 4 == 0) {
            const Ad laiAd = Ad::seed(lai, 0), soilAd = Ad::seed(soilR, 1), soilEAd = Ad::seed(soilE, 2), moistAd = Ad::seed(moisture, 3);
            const FourFractionsT<Ad> fa0 = canopyFractionsT<Ad>(laiAd, hotspot, sza, vza, raa);
            const pxad::PxFour fa1 = pxad::px_canopyFractions(laiAd, hotspot, sza, vza, raa);
            checkAd("ad.fractions.leafSun", fa0.leafSun, fa1.leafSun, s);
            checkAd("ad.fractions.soilShade", fa0.soilShade, fa1.soilShade, s);
            const HomCanopyT<Ad> ha0(laiAd);
            const pxad::PxHom ha1 = pxad::px_homBuild(laiAd);
            const auto wa0 = thermalWeightsT<Ad>(ha0, laiAd, hotspot, sza, vza, vaa - saa, leafE, soilEAd);
            const pxad::PxFour wa1 = pxad::px_thermalWeights(ha1, laiAd, hotspot, sza, vza, vaa - saa, leafE, soilEAd);
            checkAd("ad.weights.0", wa0[0], wa1.soilSun, s);
            checkAd("ad.weights.3", wa0[3], wa1.leafShade, s);
            const Ad ra0 = canopyReflectanceT<Ad>(laiAd, hotspot, sza, saa, vza, vaa, leafR, leafT, soilAd, diffuse, sunlit);
            const Ad ra1 = pxad::px_canopyReflectance(laiAd, hotspot, sza, saa, vza, vaa, leafR, leafT, soilAd, diffuse, sunlit);
            checkAd("ad.reflectance", ra0, ra1, s);
            checkAd("ad.soilEmissivity", soilEmissivityAtMoistureT<Ad>(soilE, -1.0, moistAd),
                    pxad::px_soilEmissivityAtMoisture(soilE, -1.0, moistAd), s);
        }
    }
    // ---- 结构化冠层（垄行 / 树冠；只有 double）：pixel_structured.h 与 structured_canopy.cpp 逐位对照 ----
    const int structuredSamples = std::max(1, samples / 10);
    for (int s = 0; s < structuredSamples; ++s) {
        CanopyStructure cs;
        const int kind = s % 3;
        cs.kind = kind == 0 ? CanopyKind::Row : kind == 1 ? CanopyKind::Crown : CanopyKind::Row;
        cs.rowWidth = pick(0.2, 1.5);
        cs.rowBlank = kind == 2 ? 0.01 * cs.rowWidth : pick(0.05, 1.5);  // kind 2：行间 < 3%，退化为 Beer
        cs.rowHeight = pick(0.3, 3.0);
        cs.rowAzimuth = pick(0.0, 180.0);
        cs.crownDensity = pick(0.002, 0.08);
        cs.crownVertical = pick(1.0, 6.0);
        cs.crownHorizontal = pick(0.8, 4.0);
        cs.crownBase = pick(0.0, 6.0);
        const pxd::PxStructure ps = pixelStructure(cs);
        const int edge = s % 11;
        const double lai = edge == 0 ? 0.0 : edge == 1 ? 5e-5 : pick(0.0, 7.0);
        const double hotspot = edge == 2 ? 0.0 : pick(0.01, 0.4);
        const double sza = edge == 3 ? 91.0 : pick(0.0, 88.0), vza = edge == 4 ? 0.0 : pick(0.0, 80.0);
        const double saa = pick(0.0, 360.0), vaa = edge == 5 ? saa : pick(0.0, 360.0);
        const double leafR = pick(0.02, 0.5), leafT = pick(0.0, 0.45), soilR = pick(0.05, 0.4), diffuse = pick(0.0, 1.0);
        const double leafE = pick(0.9, 1.0), soilE = pick(0.85, 1.0), soilDirect = pick(0.85, 1.0);
        const double slope = pick(1.0, 50.0), aspect = pick(0.0, 360.0);

        check("rowGap", rowGap(lai, cs.rowWidth, cs.rowBlank, cs.rowHeight, vza, vaa - saa),
              pxd::px_rowGap(lai, cs.rowWidth, cs.rowBlank, cs.rowHeight, vza, vaa - saa), s);
        check("crownGap", crownGap(lai, cs.crownDensity, cs.crownVertical, cs.crownHorizontal, vza),
              pxd::px_crownGap(lai, cs.crownDensity, cs.crownVertical, cs.crownHorizontal, vza), s);
        const FourFractions f0 = structuredFractions(cs, lai, hotspot, vza, vaa, sza, saa);
        const pxd::PxFour f1 = pxd::px_structuredFractions(ps, lai, hotspot, vza, vaa, sza, saa);
        check("sfractions.soilSun", f0.soilSun, f1.soilSun, s);
        check("sfractions.soilShade", f0.soilShade, f1.soilShade, s);
        check("sfractions.leafSun", f0.leafSun, f1.leafSun, s);
        check("sfractions.leafShade", f0.leafShade, f1.leafShade, s);

        // 节点：垄行（split）走精确半球间隙，树冠走单一土壤节点。
        const CanopyNodes n0 = structuredNodes(cs, lai, nullptr);
        double covered = 1.0, opened = 1.0;
        const double open = pxd::px_openFraction(ps);
        if (ps.kind == 1 && open > 0.0 && open < 1.0) pxd::px_soilGaps(ps, lai, open, covered, opened);
        const pxd::PxNodes n1 = pxd::px_structuredNodes(ps, lai, covered, opened);
        check("nodes.count", n0.count, n1.count, s);
        for (int a = 0; a < kStructuredNodes; ++a) {
            check("nodes.capacity", n0.capacity[a], n1.capacity[a], s);
            check("nodes.escape", n0.escape[a], n1.escape[a], s);
        }
        for (int a = 0; a < kStructuredStates; ++a)
            for (int b = 0; b < 2 * kStructuredNodes; ++b) check("nodes.arrive", n0.arrive[a][b], n1.arrive[a][b], s);

        const auto w0 = structuredThermalWeights(cs, n0, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa);
        const pxd::PxFour w1 = pxd::px_structuredThermalWeights(ps, n1, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa);
        check("sweights.0", w0[0], w1.soilSun, s);
        check("sweights.1", w0[1], w1.soilShade, s);
        check("sweights.2", w0[2], w1.leafSun, s);
        check("sweights.3", w0[3], w1.leafShade, s);
        const bool sunlit = (s % 4) != 0;
        check("sreflectance", structuredReflectance(cs, n0, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, diffuse, sunlit),
              pxd::px_structuredReflectance(ps, n1, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, diffuse, sunlit), s);
        const auto sw0 = structuredSlopeThermalWeights(cs, n0, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa, slope, aspect);
        const pxd::PxFour sw1 = pxd::px_structuredSlopeThermalWeights(ps, n1, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa, slope, aspect);
        check("slopeWeights.0", sw0[0], sw1.soilSun, s);
        check("slopeWeights.3", sw0[3], sw1.leafShade, s);
        check("slopeReflectance",
              structuredSlopeReflectance(cs, n0, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, slope, aspect, diffuse, sunlit),
              pxd::px_structuredSlopeReflectance(ps, n1, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, slope, aspect, diffuse, sunlit), s);
        // 只进指纹（原实现改调单源核前后逐位不变，2026-12-12）：其余公开接口。
        {
            const auto scatter = structuredThermalScatter(cs, n0, lai, leafE, soilE, vza, vaa, sza, saa);
            for (int k = 0; k < 4; ++k) reference.observe("structuredThermalScatter", scatter[k]);
            reference.observe("structuredShortwaveMultiple",
                              structuredShortwaveMultiple(cs, n0, lai, leafR, leafT, soilR, vza, vaa, sza, saa, 1.0 - diffuse, diffuse));
            double split[kStructuredNodes];
            structuredSplit(cs, n0, lai, vza, vaa, split);
            for (int k = 0; k < kStructuredNodes; ++k) reference.observe("structuredSplit", split[k]);
            const SlopeDirection d = slopeDirection(vza, vaa, slope, aspect);
            reference.observe("slopeDirection.zenith", d.zenith);
            reference.observe("slopeDirection.azimuth", d.azimuth);
            reference.observe("slopeDirection.facing", d.facing ? 1.0 : 0.0);
            reference.observe("slopeLocalStructure", slopeLocalStructure(cs, slope, aspect).rowAzimuth);
            reference.observe("openFraction", cs.openFraction());
            for (int a = 0; a < kStructuredNodes; ++a)
                for (int b = 0; b < kStructuredNodes; ++b) reference.observe("nodes.factors", n0.factors[a][b]);
            for (int a = 0; a < kStructuredStates; ++a) reference.observe("nodes.radiance", n0.radiance[a]);
            reference.observe("nodes.states", n0.states);
            reference.observe("nodes.split", n0.split ? 1.0 : 0.0);
            double covered0 = 0.0, opened0 = 0.0;
            if (cs.kind == CanopyKind::Row && lai > 0.0) {
                rowSoilGaps(lai, cs.rowWidth, cs.rowBlank, cs.rowHeight, covered0, opened0);
                reference.observe("rowSoilGaps", covered0);
                reference.observe("rowSoilGaps", opened0);
            }
            const StructuredLayout layout = structuredLayout(cs, n0, lai, sza, saa, sunlit);
            double absorbedNode[kStructuredNodes];
            for (int k = 0; k < kStructuredNodes; ++k) absorbedNode[k] = pick(0.0, 50.0);
            double sunMean = 0.0, shadeMean = 0.0;
            structuredComponentMeans(n0, layout, absorbedNode, s % 2 == 0, sunMean, shadeMean);
            reference.observe("structuredComponentMeans", sunMean);
            reference.observe("structuredComponentMeans", shadeMean);
            double arrivals[2 * kStructuredNodes];
            structuredSkyArrivals(n0, arrivals);
            for (int k = 0; k < 2 * kStructuredNodes; ++k) reference.observe("structuredSkyArrivals", arrivals[k]);
            const auto lw = structuredLongwave(n0, layout, leafE, soilE, pick(150.0, 450.0), pick(260.0, 330.0), pick(260.0, 320.0),
                                               pick(260.0, 320.0), pick(260.0, 315.0));
            for (int k = 0; k < 4; ++k) reference.observe("structuredLongwave", lw[k]);
            double sources[kStructuredStates], first[kStructuredNodes], total[kStructuredNodes];
            for (int k = 0; k < kStructuredStates; ++k) sources[k] = pick(0.0, 80.0);
            structuredAbsorbed(n0, soilR, leafR, leafT, arrivals, s % 2 ? sources : nullptr, first, total);
            for (int k = 0; k < kStructuredNodes; ++k) { reference.observe("structuredAbsorbed", first[k]); reference.observe("structuredAbsorbed", total[k]); }
            // 均质结构（统计锥地形、城市街道的均质植被经此进入）。
            CanopyStructure hom;
            const CanopyNodes noNodes{};
            const FourFractions hf = structuredFractions(hom, lai, hotspot, vza, vaa, sza, saa);
            reference.observe("hom.structuredFractions", hf.soilSun);
            reference.observe("hom.structuredFractions", hf.soilShade);
            reference.observe("hom.structuredFractions", hf.leafSun);
            reference.observe("hom.structuredFractions", hf.leafShade);
            const auto hw = structuredThermalWeights(hom, noNodes, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa);
            for (int k = 0; k < 4; ++k) reference.observe("hom.structuredThermalWeights", hw[k]);
            reference.observe("hom.structuredReflectance",
                              structuredReflectance(hom, noNodes, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, diffuse, sunlit));
            const auto hsw = structuredSlopeThermalWeights(hom, noNodes, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa, slope, aspect);
            for (int k = 0; k < 4; ++k) reference.observe("hom.structuredSlopeThermalWeights", hsw[k]);
            reference.observe("hom.structuredSlopeReflectance",
                              structuredSlopeReflectance(hom, noNodes, lai, hotspot, leafR, leafT, soilR, vza, vaa, sza, saa, slope, aspect, diffuse, sunlit));
            const auto sw2 = structuredSlopeThermalWeights(cs, n0, lai, hotspot, leafE, soilE, soilDirect, vza, vaa, sza, saa, slope, aspect);
            reference.observe("slopeWeights.1", sw2[1]);
            reference.observe("slopeWeights.2", sw2[2]);
            // RowHemisphere 查找表插值（每 97 个样本建一次表，表建得慢）。
            if (cs.kind == CanopyKind::Row && s % 97 == 0) {
                RowHemisphere table;
                table.build(cs);
                for (int k = 0; k < 8; ++k) {
                    double c = 0.0, o = 0.0;
                    table.at(pick(0.0, 21.0), c, o);
                    reference.observe("RowHemisphere.at", c);
                    reference.observe("RowHemisphere.at", o);
                }
                const CanopyNodes tn = structuredNodes(cs, lai, &table);
                for (int a = 0; a < kStructuredNodes; ++a) reference.observe("tableNodes.capacity", tn.capacity[a]);
                for (int a = 0; a < kStructuredStates; ++a)
                    for (int b = 0; b < 2 * kStructuredNodes; ++b) reference.observe("tableNodes.arrive", tn.arrive[a][b]);
            }
        }
    }
    // ---- 城市（pixel_urban.h 与 urban.cpp 逐位对照）：裸城市 / 均质街道植被 / 垄行 / 树冠，缓存与重算的视角因子 ----
    const int urbanSamples = std::max(1, samples / 50);
    for (int s = 0; s < urbanSamples; ++s) {
        UrbanBuilding b;
        b.length = pick(4.0, 40.0);
        b.width = pick(4.0, 30.0);
        b.height = s % 13 == 0 ? 0.0 : pick(3.0, 60.0);
        b.density = s % 17 == 0 ? 0.0 : pick(0.0002, 0.8 / (b.length * b.width));
        b.azimuth = pick(0.0, 180.0);
        const int vegetation = s % 4;  // 0 裸，1 均质，2 垄行，3 树冠
        CanopyStructure cs;
        cs.kind = vegetation == 2 ? CanopyKind::Row : vegetation == 3 ? CanopyKind::Crown : CanopyKind::Homogeneous;
        cs.rowWidth = pick(0.3, 1.2);
        cs.rowBlank = pick(0.2, 1.2);
        cs.rowHeight = pick(0.5, 2.0);
        cs.rowAzimuth = pick(0.0, 180.0);
        cs.crownDensity = pick(0.005, 0.05);
        const double lai = vegetation == 0 ? 0.0 : pick(0.2, 5.0);
        const CanopyNodes nodes = cs.structured() ? structuredNodes(cs, lai, nullptr) : CanopyNodes{};
        UrbanCanopy uc;
        uc.lai = lai;
        uc.hotspot = pick(0.05, 0.3);
        uc.structure = cs.structured() ? &cs : nullptr;
        uc.nodes = cs.structured() ? &nodes : nullptr;
        const double vza = s % 9 == 0 ? 0.0 : pick(0.0, 70.0), vaa = pick(0.0, 360.0);
        const double sza = pick(0.0, 85.0), saa = pick(0.0, 360.0), diffuse = pick(0.0, 1.0);
        const bool useCache = s % 2 == 0;
        const UrbanExchange exchange = urbanWallExchange(b, 0.0);
        const pxd::PxExchange pe = pixelExchange(exchange);
        const pxd::PxExchange pe1 = pxd::px_urbanWallExchange(pixelBuilding(b), 0.0);
        check("exchange.ok", exchange.ok ? 1.0 : 0.0, pe1.ok ? 1.0 : 0.0, s);
        for (int i = 0; i < 5; ++i) {
            check("exchange.sky", exchange.sky[i], pe1.sky[i], s);
            for (int j = 0; j < 5; ++j) check("exchange.matrix", exchange.matrix[i][j], pe1.matrix[i][j], s);
        }
        const auto w0 = urbanThermalWeights(b, uc, 0.97, 0.95, 0.92, 0.94, vza, vaa, sza, saa, useCache ? &exchange : nullptr);
        double w1[8];
        pxd::px_urbanThermalWeights(pixelBuilding(b), pixelUrbanCanopy(uc), 0.97, 0.95, 0.92, 0.94, vza, vaa, sza, saa, pe, useCache, w1);
        for (int k = 0; k < 8; ++k) check("urban.weights", w0[k], w1[k], s);
        const double r0 = urbanReflectance(b, uc, 0.2, 0.25, 0.15, 0.08, 0.05, vza, vaa, sza, saa, diffuse, s % 5 != 0,
                                           useCache ? &exchange : nullptr);
        const double r1 = pxd::px_urbanReflectance(pixelBuilding(b), pixelUrbanCanopy(uc), 0.2, 0.25, 0.15, 0.08, 0.05, vza, vaa, sza,
                                                   saa, diffuse, s % 5 != 0, pe, useCache);
        check("urban.reflectance", r0, r1, s);
        // 只进指纹（2026-12-12）：视角因子全部字段、非零源高度、街道植被的光束 / 天空反照率。
        for (int i = 0; i < 5; ++i) {
            reference.observe("exchange.sky", exchange.sky[i]);
            for (int j = 0; j < 5; ++j) reference.observe("exchange.matrix", exchange.matrix[i][j]);
        }
        for (int k = 0; k < 4; ++k) reference.observe("exchange.wallAreas", exchange.wallAreas[k]);
        const UrbanExchange raised = urbanWallExchange(b, pick(0.0, 0.5) * b.height);
        reference.observe("exchange.raised.ok", raised.ok ? 1.0 : 0.0);
        for (int i = 0; i < 5; ++i) {
            reference.observe("exchange.raised.sky", raised.sky[i]);
            for (int j = 0; j < 5; ++j) reference.observe("exchange.raised.matrix", raised.matrix[i][j]);
        }
        if (lai > 0.0) {
            reference.observe("canopyBeamAlbedo", canopyBeamAlbedo(uc, 0.08, 0.05, 0.15, sza, saa));
            reference.observe("canopySkyAlbedo", canopySkyAlbedo(uc, 0.08, 0.05, 0.15));
        }
        const auto wNoCache = urbanThermalWeights(b, uc, 0.97, 0.95, 0.92, 0.94, vza, vaa, sza, saa, nullptr);
        for (int k = 0; k < 8; ++k) reference.observe("urban.weights.noCache", wNoCache[k]);
    }
    // ---- 统计锥（pixel_cones.h 与 terrain_cones.cpp）：热红外权重逐位相同；光学的冠层项求和次序不同，相对差 ≤ 1e-10 ----
    const int coneSamples = std::max(1, samples / 400);
    double coneWorst = 0.0;
    for (int s = 0; s < coneSamples; ++s) {
        std::vector<ConeShape> shapes;
        const int count = 1 + s % 3;
        for (int k = 0; k < count; ++k)
            shapes.push_back({pick(5.0, 60.0), pick(5.0, 40.0), (s % 29 == 0) ? 0.0 : pick(0.0001, 0.6 / (count * 3.14159 * 1600.0))});
        const ConeTerrain terrain(shapes);
        if (!terrain.valid()) continue;
        std::vector<double> packed;
        if (!packConeTerrain(terrain, packed, true, kCpuConeShapes)) continue;
        const int vegetation = s % 3;
        ConeCanopy canopy;
        canopy.structure.kind = vegetation == 1 ? CanopyKind::Row : vegetation == 2 ? CanopyKind::Crown : CanopyKind::Homogeneous;
        canopy.structure.rowWidth = pick(0.3, 1.2);
        canopy.structure.rowBlank = pick(0.2, 1.2);
        canopy.structure.rowHeight = pick(0.5, 2.0);
        canopy.structure.rowAzimuth = pick(0.0, 180.0);
        canopy.structure.crownDensity = pick(0.005, 0.05);
        canopy.lai = s % 11 == 0 ? 0.0 : pick(0.2, 5.0);
        canopy.hotspot = pick(0.05, 0.3);
        const pxd::PxConeCanopy pc = pixelConeCanopy(canopy);
        const double vza = s % 7 == 0 ? 0.0 : pick(0.0, 70.0), vaa = pick(0.0, 360.0);
        const double sza = pick(0.0, 85.0), saa = pick(0.0, 360.0), diffuse = pick(0.0, 1.0);
        const auto w0 = coneThermalWeights(terrain, canopy, 0.97, 0.94, vza, vaa, sza, saa);
        const pxd::PxFour w1 = pxd::px_coneThermalWeights(packed.data(), pc, 0.97, 0.94, vza, vaa, sza, saa);
        check("cone.weights.0", w0[0], w1.soilSun, s);
        check("cone.weights.1", w0[1], w1.soilShade, s);
        check("cone.weights.2", w0[2], w1.leafSun, s);
        check("cone.weights.3", w0[3], w1.leafShade, s);
        const bool lit = s % 5 != 0;
        const double r0 = coneReflectance(terrain, canopy, 0.08, 0.05, 0.15, vza, vaa, sza, saa, diffuse, lit);
        const double r1 = pxd::px_coneReflectance(packed.data(), pc, 0.08, 0.05, 0.15, vza, vaa, sza, saa, diffuse, lit);
        reference.observe("cone.reflectance", r0);
        // 只进指纹（2026-12-12）：带垄行半球表的锥群（成像的正向路径），每 5 个样本一次；缩放冠层的散射项。
        if (canopy.structure.kind == CanopyKind::Row && s % 5 == 1) {
            RowHemisphere table;
            table.build(canopy.structure);
            ConeCanopy tabled = canopy;
            tabled.rowTable = &table;
            const auto tw = coneThermalWeights(terrain, tabled, 0.97, 0.94, vza, vaa, sza, saa);
            for (int k = 0; k < 4; ++k) reference.observe("cone.table.weights", tw[k]);
            reference.observe("cone.table.reflectance", coneReflectance(terrain, tabled, 0.08, 0.05, 0.15, vza, vaa, sza, saa, diffuse, lit));
        }
        if (!terrain.flat()) {  // 平地锥群没有面元缓存（引擎只在非平地时调用）
            const ConeScatterTerms terms = coneScatterTerms(terrain, std::max(vza, 1e-3), vaa, sza, saa);
            for (const double v : {terms.i0v, terms.eu, terms.ed, terms.p, terms.ws, terms.occupied, terms.planeView, terms.groundSunlit,
                                   terms.sww, terms.sws})
                reference.observe("cone.scatterTerms", v);
        }
        const double relative = std::abs(r0 - r1) / std::max(std::abs(r0), 1e-30);
        coneWorst = std::max(coneWorst, relative);
        if (!(relative <= 1e-10) && !(std::isnan(r0) && std::isnan(r1))) {
            if (failures < 20) std::printf("mismatch cone.reflectance sample %d: %.17g vs %.17g\n", s, r0, r1);
            ++failures;
        }
    }
    std::printf("cone check: %d samples, worst relative reflectance difference %.3g\n", coneSamples, coneWorst);
    // ---- 太阳位置（NREL SPA，2026-12-12 站心部分改为单源核前记录指纹）：随机时刻、经纬度、海拔、气压、气温（含无效值回退）。
    for (int s = 0; s < std::max(1, samples / 10); ++s) {
        const double time = pick(-2.0e9, 4.0e9);
        const double latitude = s % 31 == 0 ? (s % 2 ? 90.0 : -90.0) : pick(-89.9, 89.9);
        const double longitude = pick(-180.0, 180.0);
        const double elevation = s % 17 == 0 ? std::nan("") : pick(-400.0, 8000.0);
        const double pressure = s % 13 == 0 ? std::nan("") : pick(300.0, 1100.0);
        const double temperature = s % 11 == 0 ? 200.0 : pick(-60.0, 50.0);
        const Sun sun = solarPosition(time, latitude, longitude, elevation, pressure, temperature);
        reference.observe("spa.ok", sun.ok ? 1.0 : 0.0);
        reference.observe("spa.zenith", sun.zenith);
        reference.observe("spa.azimuth", sun.azimuth);
        // 时刻 + 站心两段（GPU 前置核的拆法）与整段 SPA 逐位相同（站心用 solarPosition 同样的海拔 / 气压 / 气温回退）。
        const SunGeocentric geo = solarGeocentric(time);
        if (sun.ok && geo.ok) {
            const pxd::PxSunGeo g{geo.nu, geo.alpha, geo.delta, geo.r};
            const double p = std::isfinite(pressure) && pressure > 0.0 && pressure <= 5000.0 ? pressure : kSpaStandardPressure;
            const double c = std::isfinite(temperature) && temperature > -90.0 && temperature < 70.0 ? temperature : kSpaStandardTemperature;
            const pxd::PxSunTopo topo = pxd::pxsun_topocentric(g, latitude, longitude, std::isfinite(elevation) ? elevation : 0.0, p, c,
                                                               kSpaAtmosphericRefraction);
            check("spa.split.zenith", sun.zenith, topo.zenith, s);
            check("spa.split.azimuth", sun.azimuth, topo.azimuth, s);
        }
    }
    std::printf("pixel kernel check: %d samples (+%d structured), %d mismatches\n", samples, structuredSamples, failures);
    return failures + reference.finish();
}
