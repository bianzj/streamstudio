// 面元耦合参照：独立求解双面元热交换和双气柱稳定度，供梯度差分使用。
#include "energyphysics.h"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

// Independent two-facet reduction of FacetEB. Each upward face sees 75%
// black sky and 25% of the other face. Black surfaces eliminate reflected
// radiosity, so the joint residual has an explicit incident field.
using namespace facetphysics;
using Pair = std::array<double, 2>;
constexpr double sigma = physconst::kStefanBoltzmann;
// 只计蒸发，水汽压差为负时潜热取零。
double latent(double t, double rs) {
  const double c = t - 273.15;
  const double es = 6.107 * std::pow(10., 7.5 * c / (237.3 + c));
  return 1.15 * (2.501 - .002361 * c) * 1e6 * physconst::kVaporMassRatio *
         std::max(0., es - 12.) /
         (1000. * (1.15 * physconst::kAirHeatCapacity / 14. + rs));
}
// 逐节点转移日照历史，交替更新长波和温度，最后输出混合通量及土柱剖面。
void march(double beam, double rs, double k, int nodes) {
  SoilProfile profiles[2][2];
  Pair t[2] = {{294., 294.}, {294., 294.}};
  for (auto &face : profiles)
    for (auto &state : face)
      state.fill(294.);
  Pair old{};
  for (int n = 0; n < nodes; ++n) {
    Pair part = n == 0 ? Pair{.25, .7} : Pair{.8, .35};
    const double sky = n == 0 ? 365. : 340.;
    const double dt = n == 0 ? 1800. : 900.;
    SoilResponse soils[2][2];
    for (int f = 0; f < 2; ++f) {
      if (n) {
        auto tr = sunlitStateTransfer(old[f], part[f]);
        applySunlitStateTransfer(tr, t[f][0], t[f][1]);
        for (size_t l = 0; l < soilLayers; ++l)
          applySunlitStateTransfer(tr, profiles[f][0][l], profiles[f][1][l]);
      }
      for (int s = 0; s < 2; ++s)
        soils[f][s] = soilResponse(profiles[f][s], 294., k, 1.6e6, dt);
    }
    Pair incoming{};
    // 阴影状态用固定散射量，向阳状态随面元和时刻调整辐射输入。
    auto sw = [&](int f, int s) {
      return s ? 38. + 10 * f : beam * (1. - .22 * f) * (1. - .12 * n);
    };
    for (int iter = 0; iter < 200; ++iter) {
      for (int f = 0; f < 2; ++f) {
        int j = 1 - f;
        incoming[f] = .75 * sky + .25 * sigma *
                                      (part[j] * std::pow(t[j][0], 4) +
                                       (1 - part[j]) * std::pow(t[j][1], 4));
      }
      double delta = 0;
      for (int f = 0; f < 2; ++f)
        for (int s = 0; s < 2; ++s) {
          // 固定本轮入射长波，以能量残差的符号缩小表温二分区间。
          auto residual = [&](double temp) {
            return sw(f, s) + incoming[f] - sigma * std::pow(temp, 4) -
                   14. * (temp - 293.) - latent(temp, rs) -
                   soils[f][s].flux(temp);
          };
          double lo = 220., hi = 360.;
          for (int b = 0; b < 60; ++b) {
            double m = (lo + hi) * .5;
            if (residual(m) > 0.)
              lo = m;
            else
              hi = m;
          }
          double updated = .5 * (lo + hi);
          delta = std::max(delta, std::abs(updated - t[f][s]));
          t[f][s] = updated;
        }
      if (delta < 1e-12)
        break;
    }
    if (n + 1 == nodes) {
      for (int f = 0; f < 2; ++f) {
        Pair le, h, g, rn;
        for (int s = 0; s < 2; ++s) {
          le[s] = latent(t[f][s], rs);
          h[s] = 14. * (t[f][s] - 293.);
          g[s] = soils[f][s].flux(t[f][s]);
          rn[s] = sw(f, s) + incoming[f] - sigma * std::pow(t[f][s], 4);
        }
        for (auto v : {le, h, g, t[f], rn})
          std::cout << part[f] * v[0] + (1 - part[f]) * v[1] << ' ';
        std::cout << t[f][0] << ' ' << t[f][1] << ' ';
      }
    }
    for (int f = 0; f < 2; ++f)
      for (int s = 0; s < 2; ++s)
        profiles[f][s] = soils[f][s].profile(t[f][s]);
    old = part;
  }
  for (auto &face : profiles)
    for (auto &profile : face)
      for (double x : profile)
        std::cout << x << ' ';
}
// 扰动气柱显热，比较只诊断和按半步松弛更新逆长度两种情况。
void stability(double perturb, bool advance) {
  for (int col = 0; col < 2; ++col) {
    double h = col ? 0. : 1.8, lai = col ? 0. : 2.3,
           current = col ? .003 : -.014;
    auto aero = aerodynamics(6., 3., h, lai, .045, current);
    // Three facets, one downward-normal ground with side 1 selected.
    double heat = col ? (-12. * .7 + (-7. + perturb) * .3) * 1.5 / 4.
                      : ((30. + perturb) * .25 + 10. * .75) * 1.3 / 4. +
                            (33. * .65 + 3. * .35) * .8 / 4.;
    double desired = inverseObukhov(heat, 1.15, 294., aero);
    double change = std::abs(desired - current) * aero.effectiveHeight;
    if (advance)
      current += .5 * (desired - current);
    aero = aerodynamics(6., 3., h, lai, .045, current);
    for (double v : {heat, desired, change, current,
                     double(aero.leafResistance), double(aero.soilResistance),
                     aero.frictionVelocity, aero.effectiveHeight})
      std::cout << v << ' ';
  }
}
// 按命令行模式分派历时或稳定度参照，每组样本占一行。
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  std::cout << std::setprecision(17);
  double x, y, z;
  int n;
  while (std::cin >> x >> y >> z >> n) {
    if (std::string(argv[1]) == "march")
      march(x, y, z, n);
    else
      stability(x, n != 0);
    std::cout << '\n';
  }
}
