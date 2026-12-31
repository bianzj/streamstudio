// PixelEB 原生时间推进参照：输出节点解及向阳、背阴土壤的热历史。
#include "pixeleb/energy.h"

#include <iomanip>
#include <iostream>
#include <limits>

using namespace stream;

// 每行先写长度，再依次写温度记录、时间间隔或温度剖面。
void writeHistory(const SoilThermalState& soil)
{
    for (const auto* series : {&soil.history, &soil.intervals, &soil.profile}) {
        std::cout << series->size();
        for (double value : *series) std::cout << ' ' << value;
        std::cout << '\n';
    }
}

// 从同一初温初始化四个分量，再按输入顺序推进气象节点。
int main()
{
    EnergySurface s;
    auto& l = s.leaf;
    auto& g = s.ground;
    int method, count;
    double initial;
    if (!(std::cin >> method >> s.maxIterations >> count >> initial
          >> s.lai >> s.height >> s.leafWidth >> s.leafEmissivity >> s.soilMoisture
          >> g.emissivity >> g.conductivity >> g.volumetricCapacity >> g.fixedResistance
          >> l.vcmax >> l.ballBerrySlope >> l.respiration)) return 1;
    for (float& value : l.temperature) if (!(std::cin >> value)) return 1;
    s.soilHeatMethod = static_cast<SoilHeatMethod>(method);
    const bool depth = s.soilHeatMethod == SoilHeatMethod::Depth;
    EnergyState state;
    state.soilSunlit = state.soilShaded = state.leafSunlit = state.leafShaded = initial;
    for (auto* soil : {&state.soilSunState, &state.soilShadeState}) {
        soil->history.push_back(initial);
        if (depth) initializeColumn(soil->profile, initial, initial, initial);
    }

    std::cout << std::setprecision(17);
    for (int i = 0; i < count; ++i) {
        Forcing f;
        ShortwaveAbsorption w;
        double sza, dt;
        bool finiteSky;
        if (!(std::cin >> f.ta >> f.ea >> f.p >> f.wind >> f.longwave >> sza >> dt >> finiteSky
              >> w.soilDiffuseSun >> w.soilDiffuseShade >> w.leafDiffuseSun >> w.leafDiffuseShade
              >> w.parLeafDiffuseSun >> w.parLeafDiffuseShade >> w.soilSunlitFraction >> w.laiSunlit)) return 2;
        if (!finiteSky) f.longwave = std::numeric_limits<double>::quiet_NaN();
        const auto d = solveEnergyNode(s, f, w, sza, true, dt, state, i + 1 == count);
        std::cout << state.soilSunlit << ' ' << state.soilShaded << ' '
                  << state.leafSunlit << ' ' << state.leafShaded << ' '
                  << state.inverseObukhov << ' ' << state.sceneSensible << '\n';
        std::cout << d.netRadiation << ' ' << d.sensible << ' ' << d.latent << ' ' << d.ground << ' '
                  << d.residual << ' ' << d.stabilityResidual << ' ' << d.gustResidual << '\n';
        std::cout << d.iterations << ' ' << d.converged << ' ' << d.fallbackUsed << '\n';
        writeHistory(state.soilSunState);
        writeHistory(state.soilShadeState);
    }
}
