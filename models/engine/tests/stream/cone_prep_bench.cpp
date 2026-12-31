// 基准（目标 stream_cone_prep_bench，EXCLUDE_FROM_ALL）：统计锥 EB 每像元时次的 CPU 准备各段耗时（几何、短波、长波算子）。
#include "pixeleb/cone_energy.h"
#include "pixeleb/energy_kernels.h"
#include "pixeleb/shortwave.h"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace stream;
using Clock = std::chrono::steady_clock;

// 改变太阳角与叶面积指数，分段计时并按像元时次输出平均微秒数；辐射构建已包含几何计算。
int main()
{
    const int n = 2000;
    ConeShape shape{20.0, 10.0, 0.001};
    CanopyStructure hom;
    std::vector<float> fesun(2001, 1.0f), fesky(2001, 1.0f);
    const SolarBins bins = makeSolarBins(fesun, fesky, 50);
    std::vector<float> rho(bins.size(), 0.1f), tau(bins.size(), 0.1f), soil(bins.size(), 0.2f);
    double tGeom = 0, tBuild = 0, tShort = 0, tLong = 0, sink = 0;
    for (int i = 0; i < n; ++i) {
        const double sza = 30.0 + (i % 40), saa = 120.0 + (i % 90), lai = 1.0 + (i % 30) * 0.1;
        auto a = Clock::now();
        const ConeEnergyGeometry g = coneEnergyGeometry(shape, sza, saa);
        auto b = Clock::now();
        ConeRadiation radiation;
        buildConeRadiation(radiation, shape, hom, lai, nullptr, sza, saa);
        auto c = Clock::now();
        const ShortwaveAbsorption s = coneShortwave(radiation, bins, rho, tau, soil, 600.0, 0.2, sza);
        auto d = Clock::now();
        double m[4][5];
        coneLongwaveOperator(radiation, 0.98, 0.95, m);
        auto e = Clock::now();
        sink += g.area[0] + s.soilDirect + m[0][0];
        tGeom += std::chrono::duration<double>(b - a).count();
        tBuild += std::chrono::duration<double>(c - b).count();
        tShort += std::chrono::duration<double>(d - c).count();
        tLong += std::chrono::duration<double>(e - d).count();
    }
    std::printf("per pixel-node (us): geometry %.1f, buildConeRadiation(incl. geometry) %.1f, coneShortwave %.1f, longwave operator %.1f  [bins %zu, sink %g]\n",
                1e6 * tGeom / n, 1e6 * tBuild / n, 1e6 * tShort / n, 1e6 * tLong / n, bins.size(), sink);
}
