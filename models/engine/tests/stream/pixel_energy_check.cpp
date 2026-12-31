// ==========================================================================
// 文件：pixel_energy_check.cpp（目标 stream_pixel_energy_check）
// 功能：单源核 pixel_energy.h 的 C++ double 实例化（pxd::pxe_solveEnergyNode）与原实现 stream::solveEnergyNode 逐位对照：
//   随机地表 / 强迫 / 短波，三种土壤热方法、冰雪上限、中性 / 稳定度修正、ground / scope 网络、kB⁻¹ 三种方案、
//   光合 C3 / C4 / 无、水分胁迫、无叶，以及 4×5 线性长波算子（统计锥的 SurfaceLongwave）；每个样本连续推进多个节点，
//   比较诊断量与状态（温度、1/L、阵风显热、土壤历史、土柱剖面）。用法：stream_pixel_energy_check [样本数]；退出码 = 不一致项数。
// ==========================================================================
#include "pixeleb/energy_kernels.h"
#include "shared/imaging/classes.h"
#include "shared/imaging/physics/radiosity.h"
#include "shared/imaging/physics/soil_emissivity.h"
#include "shared/imaging/physics/structured_canopy.h"
#include "tests/stream/reference_record.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace stream;

// 本文件独立维护逐节点对照统计和能量核参考指纹。
namespace {

int failures = 0;
long long compared = 0;
stream_check::Reference reference("pixel_energy_check");

// 除成对的 NaN 外要求双精度位型完全一致，包括零的符号。
bool sameBits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0 || (std::isnan(a) && std::isnan(b)); }

// observeOnly：只记指纹不逐位对照（单源核尚不覆盖的路径，如 row3 / crown2 长波）。
bool observeOnly = false;

// 记录基准值指纹；非只记录模式再逐位比较，并限制输出的错误详情数量。
void check(const char* what, double expected, double actual, int sample, int node)
{
    ++compared;
    reference.observe(what, expected);
    if (observeOnly || sameBits(expected, actual)) return;
    if (failures < 25)
        std::printf("mismatch %s sample %d node %d: %.17g vs %.17g\n", what, sample, node, expected, actual);
    ++failures;
}

// 统计锥的线性长波钩子：矩阵 × [L↓, σT⁴...]（与 ConeLongwaveLinear::absorbed 的应用部分同式）。
struct MatrixLongwave final : SurfaceLongwave {
    double matrix[4][5]{};
    // 把非负天空长波与四个组分的黑体出射通量乘以预设矩阵。
    std::array<double, 4> absorbed(double, double, double sky, double tss, double tsh, double tls, double tlh) const override
    {
        const double x[5] = {std::max(sky, 0.0), kStefanBoltzmann * std::pow(tss, 4.0), kStefanBoltzmann * std::pow(tsh, 4.0),
                             kStefanBoltzmann * std::pow(tls, 4.0), kStefanBoltzmann * std::pow(tlh, 4.0)};
        std::array<double, 4> out{};
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < 5; ++k) out[c] += matrix[c][k] * x[k];
        return out;
    }
    // 向调用方完整复制同一份四行五列长波算子。
    void linearOperator(double, double, double out[4][5]) const override
    {
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < 5; ++k) out[c][k] = matrix[c][k];
    }
};

// 独立核对物理边界和守恒，不仅仅比较同一份求解核的两个入口。
void checkGroundExchange(const char* classFile)
{
    // 记录物理边界失配并继续检查其余交换项。
    auto require = [](bool ok, const char* what) {
        if (!ok) { std::printf("ground exchange mismatch: %s\n", what); ++failures; }
    };
    EnergySurface surface;
    surface.lai = 2.0;
    surface.temperatureCap = kKelvin;
    surface.ground.roughness = 0.0024;
    surface.ground.canopyUnstable = 67.0;
    surface.ground.canopyStable = 220.0;
    surface.soilHeatMethod = SoilHeatMethod::Direct;
    auto s = pixelEnergySurface(surface, 1);
    require(pxd::pxe_groundPath(s, 10, 0.2, -2) == 67 && pxd::pxe_groundPath(s, 10, 0.2, 0) == 143.5 &&
            pxd::pxe_groundPath(s, 10, 0.2, 2) == 220, "forest endpoints and midpoint");
    pxd::PxeNode node{};
    node.forcing = {278, 4, 1013, 2, 900, 350};
    node.density = 1.2;
    node.soilArea = 1.0;
    node.shortwave.soilSunlitFraction = 0.5;
    node.shortwave.laiSunlit = 1.0;
    node.shortwave.soilDirect = 900;
    node.shortwave.leafDirect = 750;
    // 线性算子的第 0 列是下行长波。阳叶吸收天空辐射，保证融点以上仍有正能量余量。
    node.operatorMatrix[2][0] = s.leafEmissivity;
    double t[] = {kKelvin, kKelvin, 283, 281};
    pxd::PxeState state{};
    pxd::PxeSolution sol{};
    pxd::pxe_fluxes(s, node, 0, 0, t, state, sol);
    require(sol.component[0].melt > 0 && sol.component[2].melt == 0 && sol.component[2].residual > 0, "snow melts, warm leaf does not");
    const double above = sol.aero.commonHeat;
    const double air = t[0] - sol.component[0].sensible * (sol.aero.soil - above) / (node.density * 1004.0);
    require(above > 0 && std::abs(sol.sceneSensible - node.density * 1004.0 * (air - node.forcing.ta) / above) < 1e-8,
            "common-air heat conservation");
    state.soilSunlit = state.soilShaded = state.leafSunlit = state.leafShaded = node.forcing.ta;
    node.dtSeconds = 3600;
    node.sunlit = true;
    node.szaDeg = 30;
    pxd::pxe_prepareNode(s, state, node);
    const auto solved = pxd::pxe_solveEnergyNode(s, node, state);
    require(solved.valid && solved.converged && state.soilSunlit <= kKelvin && state.soilShaded <= kKelvin &&
            state.leafSunlit > kKelvin && solved.meltFlux > 0, "snow cap in the nonlinear solve");
    s.canopyUnstable = s.canopyStable = 0.0;
    s.boundaryKb = std::log(10.0);
    require(std::abs(pxd::pxe_groundPath(s, 10, 0.2, 0) - (10 + std::log(10.0) / 0.08)) < 1e-10, "low snow kB");
    s.lai = 0;
    auto bare = pxd::pxe_resistances(s, node.forcing, 0, node.density, 0, 0);
    require(bare.commonHeat == 0 && bare.roughness == 0.0024, "bare snow");
    if (!classFile) return;
    ClassTableOverlay overlay;
    overlay.entries = R"([{"code":1,"ground":{"surface":"snow"}},{"code":6,"ground":{"surface":"snow"}},
        {"code":7,"ground":{"canopyAirResistance":{"stable":200}}},{"code":12,"ground":{"soilBoundaryResistance":45}}])";
    std::vector<std::string> warnings, applied;
    const auto table = loadClassTable(classFile, overlay, warnings, applied);
    const auto& c = table.classes;
    require(warnings.size() == 1 && applied.size() == 3, "reject incomplete pair only");
    require(c[1].ice && c[1].ground.canopyStable == 220 && c[1].ground.canopyUnstable == 67 &&
            c[1].groundSpectrumFile == c[15].groundSpectrumFile && c[1].ground.conductivity == 0.5, "forest snow table");
    require(c[6].ice && std::abs(c[6].ground.boundaryKb - std::log(10.0)) < 1e-12 && c[6].ground.soilBoundaryResistance == 0 &&
            c[6].ground.roughness == 0.0024, "snow replaces dry shrub resistance");
    require(c[7].ground.soilBoundaryResistance == 150 && c[10].ground.soilBoundaryResistance == 150 &&
            c[12].ground.soilBoundaryResistance == 45 && table.aerodynamics.soilBoundary == 10, "dry class overrides");
    overlay.entries = R"([{"code":10,"ground":{"surface":"snow"}},{"code":10,"ground":{"surface":"soil"}}])";
    warnings.clear();
    applied.clear();
    const auto reset = loadClassTable(classFile, overlay, warnings, applied);
    const auto& grass = reset.classes[10];
    require(warnings.empty() && applied.size() == 2 && !grass.ice && grass.ground.soilBoundaryResistance == 150 &&
            grass.ground.conductivity == c[10].ground.conductivity && grass.ground.moistureResistance == c[10].ground.moistureResistance &&
            grass.groundSpectrumFile == c[10].groundSpectrumFile, "soil after seasonal snow restores grass defaults");
}

// 分别验证两种土柱离散自身的能量守恒；不要求中心与节点网格给出相同的瞬态通量。
void checkSoilColumns(const std::array<double, PXE_LAYER_COUNT>& layers)
{
    auto require = [](bool ok, const char* what) {
        if (!ok) { std::printf("soil column mismatch: %s\n", what); ++failures; }
    };
    const double conductivity = 1.37, capacity = 1.8e6;
    const std::array<double, 4> dt{{3600, 600, 7200, 60}};
    // 面元/体元：单元中心，表面至首中心的半层距离。
    facetphysics::SoilProfile facet{};
    for (size_t i = 0; i < facet.size(); ++i) facet[i] = 288.0 - 0.5 * i;
    pxd::PxeSurface pixelSurface = pixelEnergySurface(EnergySurface{}, 0);
    pixelSurface.conductivity = conductivity;
    pixelSurface.volumetricCapacity = capacity;
    std::array<double, PXE_COLUMN> pixel{};
    for (int i = 0; i < PXE_COLUMN; ++i) pixel[i] = 288.0 - 0.5 * i;
    for (const double step : dt) {
        for (const bool fixed : {false, true}) {
            const double bottom = fixed ? 276.25 : 0.0;
            const double surface = 297.0;
            const auto response = facetphysics::soilResponse(facet, bottom, conductivity, capacity, step, fixed);
            const auto next = response.profile(surface);
            const double top = response.flux(surface);
            double storage = 0.0;
            for (size_t i = 0; i < facet.size(); ++i)
                storage += capacity * (facetphysics::soilEdges[i + 1] - facetphysics::soilEdges[i])
                    * (next[i] - facet[i]) / step;
            const double leaked = fixed ? conductivity / (0.5 * (facetphysics::soilEdges[17] - facetphysics::soilEdges[16]))
                * (next[16] - bottom) : 0.0;
            const double facetError = top - storage - leaked;
            if (!(std::abs(facetError) < 1e-7 * (1 + std::abs(top))))
                std::printf("facet step %.0f fixed %d top %.9g storage %.9g leak %.9g error %.3g\n", step, int(fixed), top, storage, leaked, facetError);
            require(std::abs(facetError) < 1e-7 * (1 + std::abs(top)), "cell-centre energy balance");
            facet = next;

            pixelSurface.fixedBottom = fixed;
            pixelSurface.bottomTemperature = fixed ? bottom : 250.0;
            std::array<double, PXE_COLUMN> nextPixel{};
            pxd::pxe_columnProfile(pixel.data(), surface, pixelSurface, step, nextPixel.data());
            const double pixelSurfaceStorage = capacity * 0.5 * layers[0] * (surface - pixel[0]) / step;
            const double pixelTop = conductivity / layers[0] * (surface - nextPixel[1]) + pixelSurfaceStorage;
            double pixelStorage = pixelSurfaceStorage;
            const int integrated = fixed ? PXE_LAYER_COUNT - 1 : PXE_LAYER_COUNT;
            for (int i = 0; i < integrated; ++i) {
                const double width = 0.5 * (layers[i] + (i + 1 < PXE_LAYER_COUNT ? layers[i + 1] : 0.0));
                pixelStorage += capacity * width * (nextPixel[i + 1] - pixel[i + 1]) / step;
            }
            double pixelLeak = 0.0;
            if (fixed) {
                pixelLeak = conductivity / layers[PXE_LAYER_COUNT - 1] * (nextPixel[PXE_LAYER_COUNT - 1] - nextPixel[PXE_LAYER_COUNT]);
                require(nextPixel[PXE_LAYER_COUNT] == bottom, "pixel fixed bottom value");
            }
            const double pixelError = pixelTop - pixelStorage - pixelLeak;
            if (!(std::abs(pixelError) < 1e-7 * (1 + std::abs(pixelTop))))
                std::printf("pixel step %.0f fixed %d top %.9g storage %.9g leak %.9g error %.3g\n", step, int(fixed), pixelTop, pixelStorage, pixelLeak, pixelError);
            require(std::abs(pixelError) < 1e-7 * (1 + std::abs(pixelTop)), "pixel node energy balance");
            // 线性化返回的 G 必须等于同一表面温度下剖面推进的真实储热。
            if (!fixed) {
                pxd::PxeSoil soil{};
                soil.profileCount = PXE_COLUMN;
                for (int i = 0; i < PXE_COLUMN; ++i) soil.profile[i] = pixel[i];
                const auto linear = pxd::pxe_depthLinear(soil, step, pixelSurface);
                const double linearError = linear.intercept + linear.slope * surface - pixelTop;
                if (!(std::abs(linearError) < 1e-6)) std::printf("linear flux error %.3g\n", linearError);
                require(linear.cached && std::abs(linearError) < 1e-6,
                        "flux matches column storage");
            }
            pixel = nextPixel;
        }
    }
    // 均匀温度且表面同温时，两种离散和两种底边界的储热均不增长。
    facet.fill(292.0);
    pixel.fill(292.0);
    for (const bool fixed : {false, true}) {
        const auto response = facetphysics::soilResponse(facet, 292.0, conductivity, capacity, 3600, fixed);
        const auto next = response.profile(292.0);
        if (!(std::abs(response.flux(292.0)) < 1e-8 && std::all_of(next.begin(), next.end(),
            [](double t) { return std::abs(t - 292.0) < 1e-7; }))) std::printf("facet uniform flux %.3g maxT %.3g\n", response.flux(292.0), next[0] - 292.0);
        require(std::abs(response.flux(292.0)) < 1e-8 && std::all_of(next.begin(), next.end(),
            [](double t) { return std::abs(t - 292.0) < 1e-7; }), "facet uniform equilibrium");
        pixelSurface.fixedBottom = fixed;
        pixelSurface.bottomTemperature = 292.0;
        std::array<double, PXE_COLUMN> nextPixel{};
        pxd::pxe_columnProfile(pixel.data(), 292.0, pixelSurface, 3600, nextPixel.data());
        if (!(std::abs(pixelSurface.conductivity / layers[0] * (292.0 - nextPixel[1])) < 1e-8 &&
            std::all_of(nextPixel.begin(), nextPixel.end(), [](double t) { return std::abs(t - 292.0) < 1e-7; })))
            std::printf("pixel uniform flux %.3g maxT %.3g\n", pixelSurface.conductivity / layers[0] * (292.0 - nextPixel[1]), nextPixel[1] - 292.0);
        require(std::abs(pixelSurface.conductivity / layers[0] * (292.0 - nextPixel[1])) < 1e-8 &&
            std::all_of(nextPixel.begin(), nextPixel.end(), [](double t) { return std::abs(t - 292.0) < 1e-7; }),
            "pixel uniform equilibrium");
    }
}

}  // namespace

// 运行地面交换检查及随机能量节点对照，并按所选模式处理参考指纹。
int main(int argc, char** argv)
{
    checkGroundExchange(argc > 2 ? argv[2] : nullptr);
    std::array<double, PXE_LAYER_COUNT> layers{};
    for (int i = 0; i < PXE_LAYER_COUNT; ++i) layers[i] = pxd::pxeLayer(i);
    checkSoilColumns(layers);
    // 高 PAR 下斜率为零仍只保留呼吸与残余导度，不能由 Ci 下限反抬导度。
    for (const double g0 : {0.0, 0.01}) {
        auto leaf = pixelEnergySurface(EnergySurface{}, 0);
        leaf.pathway = 3;
        leaf.ballBerrySlope = 0.0;
        leaf.stomatalG0 = g0;
        leaf.stress = 1.0;
        leaf.moistureStress = false;
        leaf.temperatureCorrection = false;
        leaf.respiration = 0.015;
        leaf.co2 = 400;
        leaf.o2 = 209;
        pxd::PxeForcing air{};
        air.p = 1000.0;
        air.ea = 15.0;
        double gross, net;
        const double rs = pxd::pxe_leafBiochemistry(leaf, 298.15, 1000, 60, air, 1.2, 0.25, 40, gross, net);
        if (!(gross == 0 && net < 0 && (g0 == 0 ? rs == 625000 : rs > 4100 && rs < 4200))) {
            std::printf("zero slope g0 %.3g gross %.6g net %.6g rs %.6g\n", g0, gross, net, rs);
            ++failures;
        }
    }
    const int samples = reference.samples(argc > 1 ? std::atoi(argv[1]) : 3000);
    std::mt19937_64 random(20261212);
    // 从给定区间抽样，沿用固定种子的生成器使两侧获得相同输入。
    const auto pick = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(random); };
    // 由同一随机序列按指定概率选择测试分支。
    const auto chance = [&](double p) { return pick(0.0, 1.0) < p; };
    int nodesTotal = 0;
    for (int sample = 0; sample < samples; ++sample) {
        EnergySurface surface;
        surface.lai = chance(0.15) ? 0.0 : (chance(0.1) ? pick(0.01, 0.5) : pick(0.3, 7.0));
        surface.height = pick(0.1, 30.0);
        surface.leafWidth = pick(0.01, 0.2);
        surface.leafEmissivity = pick(0.94, 0.995);
        surface.soilMoisture = chance(0.05) ? std::nan("") : pick(0.02, 0.45);
        surface.ground.moistureResistance = chance(0.5);
        surface.ground.fixedResistance = pick(0.0, 800.0);
        surface.ground.saturatedMoisture = pick(0.3, 0.55);
        surface.ground.emissivity = pick(0.9, 0.99);
        surface.ground.conductivity = pick(0.3, 2.5);
        surface.ground.volumetricCapacity = pick(1.0e6, 3.0e6);
        surface.ground.heatRoughnessKb = chance(0.2) ? pick(0.5, 10.0) : 0.0;
        surface.ground.heatRoughnessScheme = static_cast<int>(random() % 3);
        const int method = static_cast<int>(random() % 3);
        surface.soilHeatMethod = method == 0 ? SoilHeatMethod::Direct : method == 1 ? SoilHeatMethod::Surface : SoilHeatMethod::Depth;
        surface.ground.fixedBottom = method == 2 && chance(0.4);
        surface.ground.bottomTemperature = chance(0.5) ? pick(270.0, 300.0) : std::nan("");
        const int pathway = static_cast<int>(random() % 5);
        surface.leaf.pathway = pathway == 4 ? 0 : (pathway == 3 ? 4 : 3);
        surface.leaf.vcmax = static_cast<float>(pick(10.0, 120.0));
        surface.leaf.ballBerrySlope = static_cast<float>(pick(4.0, 12.0));
        surface.leaf.moistureStress = chance(0.4);
        surface.leaf.temperatureCorrection = chance(0.8);
        surface.aero.minWindSpeed = pick(0.05, 0.5);
        surface.aero.maxResistance = chance(0.1) ? 0.0 : pick(100.0, 600.0);
        surface.referenceHeight = pick(2.0, 20.0);
        surface.stomatalG0 = pick(0.0, 0.05);
        surface.robustTemperature = chance(0.85);
        surface.soilHeatFraction = pick(0.1, 0.5);
        surface.maxIterations = chance(0.1) ? static_cast<int>(random() % 10 + 1) : 50;
        surface.temperatureCap = chance(0.1) ? kKelvin : 0.0;
        surface.stabilityCorrection = !chance(0.15);
        surface.canopyNetwork = chance(0.25) ? stream::unified::CanopyResistanceNetwork::scope : stream::unified::CanopyResistanceNetwork::ground;
        MatrixLongwave longwave;
        const bool linear = chance(0.2);
        if (linear) {
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < 5; ++k) longwave.matrix[c][k] = (k == 0 ? pick(0.6, 1.0) : -pick(0.0, 1.2)) * (c == k - 1 ? 1.0 : 0.3);
            surface.longwave = &longwave;
            surface.soilArea = pick(1.0, 1.4);
        }
        // 垄行 / 树冠（row3 / crown2 长波，2026-12-12 起记指纹）：每个节点按太阳位置重建节点布局。
        const bool structuredSample = !linear && surface.lai > 0.0 && chance(0.25);
        CanopyStructure canopyStructure;
        canopyStructure.kind = chance(0.5) ? CanopyKind::Row : CanopyKind::Crown;
        canopyStructure.rowWidth = pick(0.3, 1.2);
        canopyStructure.rowBlank = pick(0.2, 1.2);
        canopyStructure.rowHeight = pick(0.5, 2.5);
        canopyStructure.rowAzimuth = pick(0.0, 180.0);
        canopyStructure.crownDensity = pick(0.005, 0.05);
        StructuredRadiation structuredRadiation;
        if (structuredSample) {
            structuredRadiation.nodes = structuredNodes(canopyStructure, surface.lai);
            surface.structured = &structuredRadiation;
        }
        observeOnly = structuredSample;
        const pxd::PxeSurface packed = pixelEnergySurface(surface, linear ? 1 : 0);

        // 初始状态（PixelEB initialState：全部取起点气温；depth 方法用 initializeColumn）。
        const double start = pick(245.0, 310.0);
        EnergyState cpu;
        cpu.soilSunlit = cpu.soilShaded = cpu.leafSunlit = cpu.leafShaded = start;
        cpu.soilSunState.history = {start};
        cpu.soilShadeState.history = {start};
        if (surface.soilHeatMethod == SoilHeatMethod::Depth) {
            initializeColumn(cpu.soilSunState.profile, start, start, start,
                             surface.ground.fixedBottom ? surface.ground.bottomTemperature : std::nan(""));
            cpu.soilShadeState.profile = cpu.soilSunState.profile;
        }
        pxd::PxeState gpuState = pixelEnergyState(cpu);
        const int nodes = 2 + static_cast<int>(random() % 7);
        for (int node = 0; node < nodes; ++node) {
            Forcing forcing;
            forcing.ta = start + pick(-8.0, 12.0);
            forcing.ea = chance(0.05) ? pick(20.0, 60.0) : pick(0.5, 25.0);
            forcing.p = pick(600.0, 1040.0);
            forcing.wind = chance(0.1) ? pick(0.0, 0.3) : pick(0.3, 15.0);
            forcing.shortwave = pick(0.0, 1000.0);
            forcing.longwave = pick(150.0, 450.0);
            const double sza = chance(0.2) ? pick(90.0, 110.0) : pick(0.0, 89.0);
            const bool sunlit = sza < 90.0 && chance(0.9);
            ShortwaveAbsorption shortwave;
            shortwave.soilDirect = sunlit ? pick(0.0, 600.0) : 0.0;
            shortwave.soilDiffuseSun = pick(0.0, 120.0);
            shortwave.soilDiffuseShade = pick(0.0, 120.0);
            shortwave.leafDirect = sunlit ? pick(0.0, 500.0) : 0.0;
            shortwave.leafDiffuseSun = pick(0.0, 100.0);
            shortwave.leafDiffuseShade = pick(0.0, 100.0);
            shortwave.parLeafDirect = sunlit ? pick(0.0, 1500.0) : 0.0;
            shortwave.parLeafDiffuseSun = pick(0.0, 300.0);
            shortwave.parLeafDiffuseShade = pick(0.0, 300.0);
            shortwave.soilSunlitFraction = pick(-0.1, 1.1);
            shortwave.laiSunlit = pick(-0.2, surface.lai + 0.5);
            const double dt = node + 1 == nodes ? pick(300.0, 3600.0) : 3600.0;
            // 单源核：每节点不变量、间隔表取进入本节点时的状态。
            pxd::PxeNode packedNode{};
            packedNode.forcing = pixelEnergyForcing(forcing);
            packedNode.shortwave = pixelEnergyShortwave(shortwave);
            packedNode.szaDeg = sza;
            packedNode.sunlit = sunlit;
            packedNode.dtSeconds = dt;
            packedNode.intervals = pixelEnergyIntervals(cpu.soilSunState.intervals);
            packedNode.soilArea = surface.soilArea;
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < 5; ++k) packedNode.operatorMatrix[c][k] = longwave.matrix[c][k];
            pxd::pxe_prepareNode(packed, gpuState, packedNode);
            const double saa = pick(0.0, 360.0);
            if (structuredSample)
                structuredRadiation.layout = structuredLayout(canopyStructure, structuredRadiation.nodes, surface.lai, sza, saa, sunlit);
            const EnergyState before = cpu;
            const EnergyDiagnostics expected = solveEnergyNode(surface, forcing, shortwave, sza, sunlit, dt, cpu, true);
            const EnergyDiagnostics actual = pixelEnergyDiagnostics(pxd::pxe_solveEnergyNode(packed, packedNode, gpuState));
            if (surface.soilHeatMethod == SoilHeatMethod::Depth) {
                // Independent scalar solve: one physical column, not two profiles averaged at export.
                auto column = before.soilSunState;
                const double f = std::clamp(shortwave.soilSunlitFraction, 0.0, 1.0);
                const double top = expected.valid ? f * cpu.soilSunlit + (1.0 - f) * cpu.soilShaded : column.profile.front();
                const auto material = surface.ground.material();
                const double g = surface.soilArea * depthHeatFlux(top, column, dt, material);
                advanceThermalState(top, column, dt, material, true);
                if (cpu.soilSunState.profile != cpu.soilShadeState.profile || cpu.soilSunState.profile.size() != column.profile.size() ||
                    (expected.valid && !(std::abs(expected.ground - g) < 1e-6))) ++failures;
                else for (size_t k = 0; k < column.profile.size(); ++k)
                    if (!(std::abs(cpu.soilSunState.profile[k] - column.profile[k]) < 1e-8)) ++failures;
                if (node == 0) {
                    EnergyState held = cpu;
                    holdEnergyNode(surface, dt, held);
                    advanceThermalState(top, column, dt, material, true);
                    if (held.soilSunlit != cpu.soilSunlit || held.soilShaded != cpu.soilShaded ||
                        held.soilSunState.profile != held.soilShadeState.profile) ++failures;
                    for (size_t k = 0; k < column.profile.size(); ++k)
                        if (!(std::abs(held.soilSunState.profile[k] - column.profile[k]) < 1e-8)) ++failures;
                }
            }
            ++nodesTotal;
            check("valid", expected.valid, actual.valid, sample, node);
            check("converged", expected.converged, actual.converged, sample, node);
            check("stabilityConverged", expected.stabilityConverged, actual.stabilityConverged, sample, node);
            check("fallbackUsed", expected.fallbackUsed, actual.fallbackUsed, sample, node);
            check("jointUsed", expected.jointUsed, actual.jointUsed, sample, node);
            check("iterations", expected.iterations, actual.iterations, sample, node);
            check("netRadiation", expected.netRadiation, actual.netRadiation, sample, node);
            check("sensible", expected.sensible, actual.sensible, sample, node);
            check("latent", expected.latent, actual.latent, sample, node);
            check("ground", expected.ground, actual.ground, sample, node);
            check("residual", expected.residual, actual.residual, sample, node);
            check("stabilityResidual", expected.stabilityResidual, actual.stabilityResidual, sample, node);
            check("gustResidual", expected.gustResidual, actual.gustResidual, sample, node);
            check("ustar", expected.ustar, actual.ustar, sample, node);
            check("roughness", expected.roughness, actual.roughness, sample, node);
            check("displacement", expected.displacement, actual.displacement, sample, node);
            check("canopyWeight", expected.canopyWeight, actual.canopyWeight, sample, node);
            check("obukhovLength", expected.obukhovLength, actual.obukhovLength, sample, node);
            check("meltFlux", expected.meltFlux, actual.meltFlux, sample, node);
            check("meltLimited", expected.meltLimited, actual.meltLimited, sample, node);
            check("stabilityLimited", expected.stabilityLimited, actual.stabilityLimited, sample, node);
            check("airDensity", expected.airDensity, actual.airDensity, sample, node);
            check("state.soilSunlit", cpu.soilSunlit, gpuState.soilSunlit, sample, node);
            check("state.soilShaded", cpu.soilShaded, gpuState.soilShaded, sample, node);
            check("state.leafSunlit", cpu.leafSunlit, gpuState.leafSunlit, sample, node);
            check("state.leafShaded", cpu.leafShaded, gpuState.leafShaded, sample, node);
            check("state.inverseObukhov", cpu.inverseObukhov, gpuState.inverseObukhov, sample, node);
            check("state.sceneSensible", cpu.sceneSensible, gpuState.sceneSensible, sample, node);
            check("state.historyCount", static_cast<double>(cpu.soilSunState.history.size()), gpuState.sun.historyCount, sample, node);
            for (std::size_t k = 0; k < cpu.soilSunState.history.size() && k < PXE_HISTORY; ++k) {
                check("state.sun.history", cpu.soilSunState.history[k], gpuState.sun.history[k], sample, node);
                check("state.shade.history", cpu.soilShadeState.history[k], gpuState.shade.history[k], sample, node);
            }
            for (std::size_t k = 0; k < cpu.soilSunState.profile.size() && k < PXE_COLUMN; ++k) {
                check("state.sun.profile", cpu.soilSunState.profile[k], gpuState.sun.profile[k], sample, node);
                check("state.shade.profile", cpu.soilShadeState.profile[k], gpuState.shade.profile[k], sample, node);
            }
            // 只进指纹（2026-12-12）：同化的残差（energyResiduals，double 与 Ad；Ad 的种子与 pixeleb.cpp 相同：组分温度 0–3、
            // 土壤水分 4、Vcmax 5、LAI 6；土壤发射率、热惯量与短波分量随控制量变化）。
            {
                const EnergyInputsT<double> base = energyInputs(surface, shortwave, cpu);
                const auto r = energyResiduals<double>(surface, base, forcing, sza, sunlit, dt, before, cpu.inverseObukhov, cpu.sceneSensible);
                for (int k = 0; k < 4; ++k) reference.observe("residual.double", r[k]);
                EnergyInputsT<Ad> x;
                x.soilSunlit = Ad::seed(base.soilSunlit, 0);
                x.soilShaded = Ad::seed(base.soilShaded, 1);
                x.leafSunlit = Ad::seed(base.leafSunlit, 2);
                x.leafShaded = Ad::seed(base.leafShaded, 3);
                const double moisture = std::isfinite(surface.soilMoisture) ? surface.soilMoisture : 0.2;
                x.soilMoisture = Ad::seed(moisture, 4);
                x.vcmax = Ad::seed(base.vcmax, 5);
                x.lai = Ad::seed(base.lai, 6);
                const bool moistSoil = sample % 2 == 0;
                x.soilEmissivity = moistSoil ? soilEmissivityAtMoistureT<Ad>(surface.ground.emissivity, 0.985, x.soilMoisture)
                                             : Ad(base.soilEmissivity);
                if (moistSoil) {
                    Ad conductivity, capacity;
                    johansenSoilThermal<Ad>(surface.ground.saturatedMoisture, x.soilMoisture, conductivity, capacity);
                    x.soilInertia = ad::sqrt(conductivity * capacity);
                } else x.soilInertia = Ad(base.soilInertia);
                // 给标量叠加两项控制变量扰动，构造带导数的测试输入。
                const auto vary = [&](double value, double a, double b) { return Ad(value) + a * (x.lai - base.lai) + b * (x.soilMoisture - moisture); };
                x.soilDirect = vary(base.soilDirect, -20.0, 3.0);
                x.soilDiffuseSun = vary(base.soilDiffuseSun, -5.0, 1.0);
                x.soilDiffuseShade = vary(base.soilDiffuseShade, -4.0, 0.5);
                x.leafDirect = vary(base.leafDirect, 10.0, 0.0);
                x.leafDiffuseSun = vary(base.leafDiffuseSun, 3.0, 0.0);
                x.leafDiffuseShade = vary(base.leafDiffuseShade, 2.0, 0.0);
                x.parSun = vary(base.parSun, 30.0, 0.0);
                x.parShade = vary(base.parShade, 10.0, 0.0);
                x.soilSunlitFraction = vary(base.soilSunlitFraction, -0.1, 0.0);
                x.laiSunlit = vary(base.laiSunlit, 0.4, 0.0);
                const auto ra = energyResiduals<Ad>(surface, x, forcing, sza, sunlit, dt, before, cpu.inverseObukhov, cpu.sceneSensible);
                for (int k = 0; k < 4; ++k) {
                    reference.observe("residual.ad", ra[k].v);
                    for (int d = 0; d < kAdSize; ++d) reference.observe("residual.ad.d", ra[k].d[d]);
                }
            }
            // 间隔表推进与原式相同。
            pxd::PxeIntervals next{};
            pxd::pxe_advanceIntervals(packedNode.intervals, dt, next);
            check("intervals.count", static_cast<double>(cpu.soilSunState.intervals.size()), next.count, sample, node);
            for (int k = 0; k < next.count && k < static_cast<int>(cpu.soilSunState.intervals.size()); ++k)
                check("intervals", cpu.soilSunState.intervals[k], next.values[k], sample, node);
            if (failures > 200) break;
        }
        if (failures > 200) break;
    }
    std::printf("pixel energy check: %d samples, %d nodes, %lld comparisons, %d mismatches\n", samples, nodesTotal, compared, failures);
    // ---- 均质 hom3 的长波与吸收（double 与 Ad，2026-12-12）：只进指纹（原实现改调单源核前后逐位不变，含导数）。
    for (int sample = 0; sample < samples; ++sample) {
        const double laiValue = sample % 13 == 0 ? 0.0 : pick(0.01, 7.0);
        const double le = pick(0.9, 0.995), se = pick(0.85, 0.99), sky = pick(150.0, 450.0), sza = pick(0.0, 100.0);
        const bool lit = sample % 7 != 0;
        const double t[4] = {pick(250.0, 330.0), pick(250.0, 320.0), pick(250.0, 320.0), pick(250.0, 315.0)};
        const HomCanopy nodes(laiValue);
        const auto lw = homLongwave<double>(nodes, le, se, sky, t[0], t[1], t[2], t[3], sza, lit);
        reference.observe("homLongwave.double", lw.soilSun);
        reference.observe("homLongwave.double", lw.soilShade);
        reference.observe("homLongwave.double", lw.leafSun);
        reference.observe("homLongwave.double", lw.leafShade);
        const Ad laiAd = Ad::seed(laiValue, 0);
        const HomCanopyT<Ad> nodesAd(laiAd);
        const Ad leAd = Ad::seed(le, 1), seAd = Ad::seed(se, 2);
        const Ad tAd[4] = {Ad::seed(t[0], 3), Ad::seed(t[1], 4), Ad::seed(t[2], 5), Ad::seed(t[3], 6)};
        const auto lwAd = homLongwave<Ad>(nodesAd, leAd, seAd, sky, tAd[0], tAd[1], tAd[2], tAd[3], sza, lit);
        for (const Ad* value : {&lwAd.soilSun, &lwAd.soilShade, &lwAd.leafSun, &lwAd.leafShade}) {
            reference.observe("homLongwave.ad", value->v);
            for (int k = 0; k < kAdSize; ++k) reference.observe("homLongwave.ad.d", value->d[k]);
        }
        // homAbsorbed：光束到达 + 可选发射源（urban_energy 的街道植被用法）。
        const double rho = pick(0.0, 0.6), tau = pick(0.0, 0.6 - rho), soil = pick(0.0, 0.5);
        double arrivals[2 * kHomNodes]{}, sources[kHomStates]{}, first[kHomNodes], total[kHomNodes];
        for (int k = 0; k < kHomNodes; ++k) arrivals[2 * k + 1] = pick(0.0, 1.0);
        for (int k = 0; k < kHomStates; ++k) sources[k] = pick(0.0, 100.0);
        homAbsorbed<double>(nodes, soil, rho, tau, arrivals, sample % 2 ? sources : nullptr, first, total);
        for (int k = 0; k < kHomNodes; ++k) { reference.observe("homAbsorbed.double", first[k]); reference.observe("homAbsorbed.double", total[k]); }
        Ad arrivalsAd[2 * kHomNodes], sourcesAd[kHomStates], firstAd[kHomNodes], totalAd[kHomNodes];
        for (int k = 0; k < 2 * kHomNodes; ++k) arrivalsAd[k] = Ad(arrivals[k]);
        for (int k = 0; k < kHomStates; ++k) sourcesAd[k] = Ad::seed(sources[k], 7);
        homAbsorbed<Ad>(nodesAd, Ad::seed(soil, 2), Ad(rho), Ad(tau), arrivalsAd, sample % 2 ? sourcesAd : nullptr, firstAd, totalAd);
        for (int k = 0; k < kHomNodes; ++k)
            for (const Ad* value : {&firstAd[k], &totalAd[k]}) {
                reference.observe("homAbsorbed.ad", value->v);
                for (int d = 0; d < kAdSize; ++d) reference.observe("homAbsorbed.ad.d", value->d[d]);
            }
    }
    // ---- 城市（2026-12-12）：单源核 pxe_solveUrbanNode + CPU 准备 / 提交 与 solveUrbanEnergyNode 对照。长波算子与热通量线性化
    // 只差舍入，判据为容差：组分温度 ≤ 1e-6 K、通量 ≤ 1e-6 W m-2 + 1e-9 相对（迭代分支在阈值附近可能翻转，单列统计）。
    int urbanOver = 0, urbanBranch = 0, urbanNodes = 0;
    double urbanWorstT = 0.0, urbanWorstFlux = 0.0;
    for (int sample = 0; sample < samples / 4; ++sample) {
        UrbanEnergySetup setup;
        setup.building = UrbanBuilding{pick(5.0, 60.0), pick(5.0, 40.0), pick(3.0, 80.0), pick(0.0002, 0.003), pick(0.0, 180.0)};
        if (!setup.building.valid() || setup.building.footprint() > 0.9) continue;
        setup.exchange = urbanWallExchange(setup.building, 0.0);
        setup.canopy.lai = chance(0.4) ? 0.0 : pick(0.2, 4.0);
        setup.roofEmissivity = pick(0.85, 0.97);
        setup.wallEmissivity = pick(0.85, 0.97);
        setup.streetEmissivity = pick(0.9, 0.97);
        setup.envelopeLayers = 1 + static_cast<int>(random() % 5);
        setup.heatRoughnessKb = chance(0.2) ? pick(1.0, 8.0) : 0.0;
        EnergySurface surface;
        surface.lai = setup.canopy.lai;
        surface.height = pick(0.5, 15.0);
        const int method = static_cast<int>(random() % 3);
        surface.soilHeatMethod = method == 0 ? SoilHeatMethod::Direct : method == 1 ? SoilHeatMethod::Surface : SoilHeatMethod::Depth;
        surface.stabilityCorrection = !chance(0.15);
        surface.referenceHeight = pick(2.0, 100.0);
        const double start = pick(265.0, 305.0);
        UrbanEnergyState cpu;
        initializeUrbanState(cpu, setup, start, surface.soilHeatMethod);
        UrbanEnergyState gpuSide = cpu;
        std::array<double, 3> priorShare{};
        const int nodes = 2 + static_cast<int>(random() % 5);
        for (int node = 0; node < nodes; ++node) {
            Forcing forcing;
            forcing.ta = start + pick(-6.0, 10.0);
            forcing.ea = pick(1.0, 25.0);
            forcing.p = pick(850.0, 1035.0);
            forcing.wind = pick(0.2, 12.0);
            forcing.longwave = pick(200.0, 450.0);
            const double sza = pick(0.0, 100.0), saa = pick(0.0, 360.0);
            const bool lit = sza < 90.0;
            UrbanShortwave sw;
            for (int k = 0; k < 8; ++k) { sw.direct[k] = lit ? pick(0.0, 500.0) : 0.0; sw.diffuse[k] = pick(0.0, 150.0); }
            sw.parDirect = lit ? pick(0.0, 1200.0) : 0.0;
            sw.parSun = pick(0.0, 300.0);
            sw.parShade = pick(0.0, 300.0);
            sw.soilSunlitFraction = pick(0.0, 1.0);
            sw.laiSunlit = pick(0.0, setup.canopy.lai);
            const double dt = 3600.0;
            const pxd::PxeUrbanNode packed = packUrbanNode(setup, surface, forcing, sw, sza, saa, lit, dt, gpuSide);
            // 还未推进传热：按新受光面积混合后，每个储热节点的面积加权温度必须保持不变。
            for (int pair = 0; pair < 3; ++pair) {
                const int k = 2 * pair;
                const double area = packed.weights[k] + packed.weights[k + 1];
                if (!(area > 0)) continue;
                const double share = packed.weights[k] / area;
                auto conserved = [&](const auto& oldSun, const auto& oldShade, const auto& sun, const auto& shade) {
                    for (size_t i = 0; i < sun.size(); ++i) {
                        const double before = priorShare[pair] * oldSun[i] + (1 - priorShare[pair]) * oldShade[i];
                        const double after = share * sun[i] + (1 - share) * shade[i];
                        if (!(std::abs(before - after) < 1e-9)) {
                            if (failures++ < 5) std::printf("urban history pair %d: %.10g -> %.10g K\n", pair, before, after);
                            break;
                        }
                    }
                };
                if (pair < 2) conserved(cpu.envelope[k], cpu.envelope[k + 1], gpuSide.envelope[k], gpuSide.envelope[k + 1]);
                else {
                    conserved(cpu.streetSun.profile, cpu.streetShade.profile, gpuSide.streetSun.profile, gpuSide.streetShade.profile);
                    conserved(cpu.streetSun.history, cpu.streetShade.history, gpuSide.streetSun.history, gpuSide.streetShade.history);
                }
                priorShare[pair] = share;
            }
            pxd::PxeUrbanState state = pixelUrbanState(gpuSide);
            const UrbanEnergyResult expected = solveUrbanEnergyNode(setup, surface, forcing, sw, sza, saa, lit, dt, cpu);
            const UrbanEnergyResult actual = pixelUrbanResult(pxd::pxe_solveUrbanNode(pixelEnergySurface(surface, 0), packed, state), packed);
            commitUrbanState(setup, surface, dt, state, gpuSide);
            ++urbanNodes;
            for (int k = 0; k < 8; ++k) reference.observe("urban.temperature", cpu.temperatures[k]);
            reference.observe("urban.netRadiation", expected.netRadiation);
            reference.observe("urban.sensible", expected.sensible);
            reference.observe("urban.latent", expected.latent);
            reference.observe("urban.ground", expected.ground);
            reference.observe("urban.iterations", expected.iterations);
            if (expected.iterations != actual.iterations || expected.converged != actual.converged || expected.valid != actual.valid) {
                ++urbanBranch;
                gpuSide = cpu;  // 分支不同后重新同步，后续节点继续逐节点比较
                continue;
            }
            double dT = 0.0;
            for (int k = 0; k < 8; ++k) dT = std::max(dT, std::abs(cpu.temperatures[k] - gpuSide.temperatures[k]));
            const double flux[4][2] = {{expected.netRadiation, actual.netRadiation}, {expected.sensible, actual.sensible},
                                       {expected.latent, actual.latent}, {expected.ground, actual.ground}};
            double dF = 0.0;
            for (const auto& pair : flux) dF = std::max(dF, std::abs(pair[0] - pair[1]) / (1e-6 + 1e-9 * std::abs(pair[0])));
            urbanWorstT = std::max(urbanWorstT, dT);
            urbanWorstFlux = std::max(urbanWorstFlux, dF);
            if (dT > 1e-6 || dF > 1.0) {
                if (urbanOver < 10)
                    std::printf("urban over: sample %d node %d dT %.3g K, flux %.3g x tolerance (iterations %d)\n", sample, node, dT, dF,
                                expected.iterations);
                ++urbanOver;
            }
            gpuSide = cpu;
        }
    }
    std::printf("urban energy check: %d nodes, branch differences %d, over tolerance %d, worst dT %.3g K, worst flux %.3g x tolerance\n",
                urbanNodes, urbanBranch, urbanOver, urbanWorstT, urbanWorstFlux);
    failures += urbanOver + (urbanBranch * 100 > urbanNodes ? urbanBranch : 0);
    failures += reference.finish();
    return failures;
}
