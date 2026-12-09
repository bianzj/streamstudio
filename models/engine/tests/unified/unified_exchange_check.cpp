// ==========================================================================
// 文件：tests/unified/unified_exchange_check.cpp
// 功能：2026-12-08 公式统一（规范 §0）：统一公式库 C++ 版（shared/physics/unified_exchange.h）与 Python 版
//       （python/stream-jax/streamjax/physics/unified_exchange.py）的一致性检查。
//       1. 读取 unified_exchange_vectors.txt（Python 生成），逐行用 double 版函数重算并比对
//          （相对容差缺省 1e-12；|期望| 很小时另设绝对下限 1e-13，用于 0 附近的输出）。
//       2. 用 Ad（Dual<8>）实例化全部模板，核对 Ad 值与 double 值逐位相同，导数与中心差分一致（容差 1e-6）。
//       3. 2026-12-09 方法选项：option 行（取值解析，与 Python 别名表比对）；枚举往返、旧整数编码、天空方向辐亮度
//          半球积分归一化（1e-9）的单元检查。
// 构建：tests/unified/build-check.ps1（MSVC 直接编译，不经 CMake，不链接 GDAL）。
// 用法：unified_exchange_check.exe <vectors.txt> [相对容差]；退出码 = 失败项数。
// ==========================================================================
#include "shared/physics/unified_exchange.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace stream;
namespace ue = stream::unified;
using Vec = std::vector<double>;
using Fn = std::function<Vec(const Vec&)>;

namespace {

int I(double x) { return static_cast<int>(std::lround(x)); }

std::map<std::string, Fn> table()
{
    std::map<std::string, Fn> t;
    t["zeta"] = [](const Vec& a) { return Vec{ue::zeta(a[0], a[1])}; };
    t["psim"] = [](const Vec& a) { return Vec{ue::psim(a[0])}; };
    t["psih"] = [](const Vec& a) { return Vec{ue::psih(a[0])}; };
    t["phih"] = [](const Vec& a) { return Vec{ue::phih(a[0])}; };
    t["inverse_obukhov"] = [](const Vec& a) { return Vec{ue::inverseObukhov(a[0], a[1], a[2], a[3], a[4])}; };
    t["phstar"] = [](const Vec& a) { return Vec{ue::phstar(a[0], a[1], a[2], a[3])}; };
    t["roughness_sublayer_resistance"] = [](const Vec& a) { return Vec{ue::roughnessSublayerResistance(a[0], a[1], a[2], a[3], a[4])}; };
    t["canopy_top_kh"] = [](const Vec& a) { return Vec{ue::canopyTopKh(a[0], a[1], a[2], a[3], a[4])}; };
    t["convective_velocity"] = [](const Vec& a) { return Vec{ue::convectiveVelocity(a[0], a[1], a[2])}; };
    t["effective_wind"] = [](const Vec& a) { return Vec{ue::effectiveWind(a[0], a[1])}; };
    t["air_kinematic_viscosity"] = [](const Vec& a) { return Vec{ue::airKinematicViscosity(a[0], a[1])}; };
    t["kb_yang2008"] = [](const Vec& a) { return Vec{ue::kbYang2008(a[0], a[1], a[2], a[3], a[4])}; };
    t["kb_kanda2007"] = [](const Vec& a) { return Vec{ue::kbKanda2007(a[0], a[1], a[2])}; };
    t["kb_brutsaert_smooth"] = [](const Vec& a) { return Vec{ue::kbBrutsaertSmooth(a[0], a[1], a[2])}; };
    t["heat_roughness_kb"] = [](const Vec& a) { return Vec{ue::heatRoughnessKb(I(a[0]), a[1], a[2], a[3], a[4], a[5], a[6])}; };
    t["heat_roughness"] = [](const Vec& a) { return Vec{ue::heatRoughness(a[0], a[1])}; };
    t["friction_velocity"] = [](const Vec& a) { return Vec{ue::frictionVelocity(a[0], a[1], a[2], a[3])}; };
    t["wind_at_height"] = [](const Vec& a) { return Vec{ue::windAtHeight(a[0], a[1], a[2], a[3], a[4])}; };
    t["bulk_resistance"] = [](const Vec& a) { return Vec{ue::bulkResistance(a[0], a[1], a[2], a[3], a[4])}; };
    t["frontal_area_index"] = [](const Vec& a) { return Vec{ue::frontalAreaIndex(a[0], a[1], a[2], a[3])}; };
    t["macdonald_displacement"] = [](const Vec& a) { return Vec{ue::macdonaldDisplacement(a[0], a[1])}; };
    t["macdonald_roughness"] = [](const Vec& a) { return Vec{ue::macdonaldRoughness(a[0], a[1], a[2])}; };
    t["roof_wind"] = [](const Vec& a) { return Vec{ue::roofWind(a[0], a[1], a[2], a[3], a[4], a[5])}; };
    t["masson_canyon_wind"] = [](const Vec& a) { return Vec{ue::massonCanyonWind(a[0], a[1], a[2], a[3], a[4], a[5], a[6])}; };
    t["tarp_natural_convection"] = [](const Vec& a) { return Vec{ue::tarpNaturalConvection(a[0], a[1])}; };
    t["doe2_forced_term"] = [](const Vec& a) { return Vec{ue::doe2ForcedTerm(a[0], I(a[1]))}; };
    t["doe2_convection"] = [](const Vec& a) { return Vec{ue::doe2Convection(a[0], a[1], a[2], a[3], I(a[4]))}; };
    t["cylinder_nusselt"] = [](const Vec& a) { return Vec{ue::cylinderNusselt(a[0], a[1])}; };
    t["cylinder_convection"] = [](const Vec& a) { return Vec{ue::cylinderConvection(a[0], a[1], a[2])}; };
    t["leaf_boundary_resistance"] = [](const Vec& a) { return Vec{ue::leafBoundaryResistance(a[0], a[1])}; };
    t["canopy_leaf_boundary_resistance"] = [](const Vec& a) { return Vec{ue::canopyLeafBoundaryResistance(a[0], a[1], a[2])}; };
    t["soil_path_resistance"] = [](const Vec& a) { return Vec{ue::soilPathResistance(a[0], a[1], a[2])}; };
    t["leaf_path_resistance_ground"] = [](const Vec& a) { return Vec{ue::leafPathResistanceGround(a[0], a[1], a[2], a[3])}; };
    t["leaf_path_resistance_per_leaf"] = [](const Vec& a) { return Vec{ue::leafPathResistancePerLeaf(a[0], a[1], a[2], a[3])}; };
    t["prata_emissivity"] = [](const Vec& a) { return Vec{ue::prataEmissivity(a[0], a[1])}; };
    t["prata_longwave"] = [](const Vec& a) { return Vec{ue::prataLongwave(a[0], a[1])}; };
    t["swinbank_longwave"] = [](const Vec& a) { return Vec{ue::swinbankLongwave(a[0])}; };
    t["clear_sky_longwave"] = [](const Vec& a) { return Vec{ue::clearSkyLongwave(a[0], a[1])}; };
    t["sky_temperature"] = [](const Vec& a) { return Vec{ue::skyTemperature(a[0])}; };
    t["sky_longwave"] = [](const Vec& a) { return Vec{ue::skyLongwave(a[0])}; };
    t["saturation_vapour_pressure"] = [](const Vec& a) { return Vec{ue::saturationVapourPressure(a[0])}; };
    t["leaf_surface_vapour_pressure"] = [](const Vec& a) { return Vec{ue::leafSurfaceVapourPressure(a[0], a[1], a[2], a[3])}; };
    t["leaf_surface_co2"] = [](const Vec& a) { return Vec{ue::leafSurfaceCO2(a[0], a[1], a[2])}; };
    t["ball_berry_conductance"] = [](const Vec& a) { return Vec{ue::ballBerryConductance(a[0], a[1], a[2], a[3], a[4])}; };
    t["ball_berry_stomatal_conductance"] = [](const Vec& a) {
        return Vec{ue::ballBerryStomatalConductance(a[0], a[1], a[2], a[3], a[4], a[5], a[6])};
    };
    t["ball_berry_ci_target"] = [](const Vec& a) { return Vec{ue::ballBerryCiTarget(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])}; };
    t["ball_berry_solve"] = [](const Vec& a) {
        ue::BallBerryParams<double> p;
        p.ca = a[0]; p.gb = a[1]; p.ea = a[2]; p.ei = a[3]; p.g0 = a[4]; p.slope = a[5]; p.ciMinFraction = a[6];
        const double vmax = a[7], gamma = a[8], k = a[9], rd = a[10];
        const auto r = ue::ballBerrySolve([&](double ci) { return vmax * (ci - gamma) / (ci + k) - rd; }, p);
        return Vec{r.ci, r.cs, r.gs, r.a, r.es, r.rhs, double(r.iterations), r.converged ? 1.0 : 0.0, r.closed ? 1.0 : 0.0};
    };
    t["molar_to_velocity"] = [](const Vec& a) { return Vec{ue::molarToVelocity(a[0], a[1])}; };
    t["velocity_to_molar"] = [](const Vec& a) { return Vec{ue::velocityToMolar(a[0], a[1])}; };
    t["vapour_resistance"] = [](const Vec& a) { return Vec{ue::vapourResistance(a[0], a[1], a[2], a[3])}; };
    t["sellers_soil_resistance"] = [](const Vec& a) { return Vec{ue::sellersSoilResistance(a[0], a[1])}; };
    t["johansen_soil_thermal"] = [](const Vec& a) {
        const auto s = ue::johansenSoilThermal(a[0], a[1]);
        return Vec{s.conductivity, s.volumetricCapacity};
    };
    t["soil_column_layers"] = [](const Vec& a) { return ue::soilColumnLayers(a[0], a[1], a[2]); };
    t["indoor_surface_flux"] = [](const Vec& a) { return Vec{ue::indoorSurfaceFlux(a[0], a[1])}; };
    t["charnock_roughness"] = [](const Vec& a) { return Vec{ue::charnockRoughness(a[0], a[1])}; };
    t["charnock_solve"] = [](const Vec& a) {
        const auto w = ue::charnockSolve(a[0], a[1], a[2], a[3]);
        return Vec{w.ustar, w.z0m};
    };
    // 2026-12-09 方法选项：新函数（方法参数为整数编码，7 = 未知编码）。
    t["constant_heat_roughness_kb"] = [](const Vec& a) {
        const auto r = ue::constantHeatRoughnessKb(a[0]);
        return Vec{r.value, r.fellBack ? 1.0 : 0.0};
    };
    t["urban_roughness_rule_of_thumb"] = [](const Vec& a) {
        const auto r = ue::urbanRoughnessRuleOfThumb(a[0]);
        return Vec{r.displacement, r.z0m};
    };
    t["urban_displacement_roughness"] = [](const Vec& a) {
        const auto r = ue::urbanDisplacementRoughness(static_cast<ue::UrbanRoughnessMethod>(I(a[0])), a[1], a[2], a[3]);
        return Vec{r.displacement, r.z0m};
    };
    t["scope_soil_resistance"] = [](const Vec& a) { return Vec{ue::scopeSoilResistance(a[0], a[1], a[2], a[3])}; };
    t["scope_leaf_resistance"] = [](const Vec& a) { return Vec{ue::scopeLeafResistance(a[0], a[1], a[2], a[3])}; };
    t["scope_leaf_resistance_ground"] = [](const Vec& a) { return Vec{ue::scopeLeafResistanceGround(a[0], a[1], a[2], a[3])}; };
    t["canopy_soil_resistance"] = [](const Vec& a) {
        return Vec{ue::canopySoilResistance(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    t["canopy_leaf_resistance_per_leaf"] = [](const Vec& a) {
        return Vec{ue::canopyLeafResistancePerLeaf(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    t["canopy_leaf_resistance_ground"] = [](const Vec& a) {
        return Vec{ue::canopyLeafResistanceGround(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    t["sky_emissivity_brutsaert1975"] = [](const Vec& a) { return Vec{ue::skyEmissivityBrutsaert1975(a[0], a[1])}; };
    t["brutsaert_longwave"] = [](const Vec& a) { return Vec{ue::brutsaertLongwave(a[0], a[1])}; };
    t["clear_sky_longwave_method"] = [](const Vec& a) {
        const auto r = ue::clearSkyLongwave(static_cast<ue::LongwaveFallback>(I(a[0])), a[1], a[2]);
        return Vec{r.value, r.fellBack ? 1.0 : 0.0};
    };
    t["sky_angular_radiance"] = [](const Vec& a) {
        return Vec{ue::skyAngularRadiance(a[0], a[1], static_cast<ue::SkyAngularModel>(I(a[2])), a[3])};
    };
    return t;
}

Vec parse(const std::string& text)
{
    Vec out;
    std::istringstream in(text);
    std::string token;
    while (in >> token) out.push_back(std::strtod(token.c_str(), nullptr));
    return out;
}

std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r");
    const auto b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

bool close(double got, double want, double rel, bool& usedAbs)
{
    usedAbs = false;
    if (std::isnan(want) || std::isnan(got)) return std::isnan(want) && std::isnan(got);
    if (std::isinf(want) || std::isinf(got)) return got == want;
    const double diff = std::abs(got - want);
    if (diff <= rel * std::max(std::abs(got), std::abs(want))) return true;
    if (diff <= 1.0e-13) { usedAbs = true; return true; }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// Ad (Dual<8>) checks: the value equals the double result bit for bit; the derivative matches a central difference.
// ---------------------------------------------------------------------------------------------------------------------
int adFailures = 0, adChecks = 0;

template <class F>
void adCheck(const char* name, F f, Vec x, int seed, double tol = 1.0e-6)
{
    ++adChecks;
    std::vector<Ad> xa;
    for (size_t i = 0; i < x.size(); ++i) xa.push_back(Ad::seed(x[i], static_cast<int>(i) == seed ? 0 : -1));
    const Ad y = f(xa);
    const double yd = ad::value(f(std::vector<double>(x.begin(), x.end())));
    const double h = std::max(1.0e-6 * std::abs(x[seed]), 1.0e-8);
    Vec xp = x, xm = x;
    xp[seed] += h;
    xm[seed] -= h;
    const double fd = (ad::value(f(xp)) - ad::value(f(xm))) / (2.0 * h);
    const bool sameValue = y.v == yd || (std::isnan(y.v) && std::isnan(yd));
    const bool okDeriv = std::abs(y.d[0] - fd) <= tol * std::max({1.0, std::abs(fd), std::abs(y.d[0])});
    if (!sameValue || !okDeriv) {
        ++adFailures;
        std::printf("AD FAIL %-34s value %.17g vs %.17g, d/dx%d %.10g vs fd %.10g\n", name, y.v, yd, seed, y.d[0], fd);
    }
}

void adTests()
{
    adCheck("psim unstable", [](const auto& v) { return ue::psim(v[0]); }, {-0.7}, 0);
    adCheck("psih stable", [](const auto& v) { return ue::psih(v[0]); }, {0.4}, 0);
    adCheck("phstar", [](const auto& v) { return ue::phstar(v[0], 25.0, v[1], -0.05); }, {10.0, 7.0}, 1);
    adCheck("rar d/d(d)", [](const auto& v) { return ue::roughnessSublayerResistance(v[0], 25.0, 10.0, v[1], -0.03); }, {0.4, 7.0}, 1);
    adCheck("kh d/du*", [](const auto& v) { return ue::canopyTopKh(v[0], 25.0, 10.0, 7.0, 0.01); }, {0.4}, 0);
    adCheck("w* d/dH", [](const auto& v) { return ue::convectiveVelocity(v[0], 1.2, 300.0); }, {250.0}, 0);
    adCheck("kbYang d/dz0", [](const auto& v) { return ue::kbYang2008(v[0], 0.3, 200.0, 1.2, 1.46e-5); }, {0.01}, 0);
    adCheck("kbYang d/du*", [](const auto& v) { return ue::kbYang2008(0.01, v[0], 200.0, 1.2, 1.46e-5); }, {0.3}, 0);
    // 2026-12-08：H = 0 时 |T*|^¼ 用 max(|T*|, 1e-12)，导数须有限（与差分一致）。
    adCheck("kbYang d/du* at H=0", [](const auto& v) { return ue::kbYang2008(0.01, v[0], 0.0, 1.2, 1.46e-5); }, {0.3}, 0);
    adCheck("kbYang d/dH at H=0", [](const auto& v) { return ue::kbYang2008(0.01, 0.3, v[0], 1.2, 1.46e-5); }, {0.0}, 0);
    adCheck("kbKanda d/dz0", [](const auto& v) { return ue::kbKanda2007(v[0], 0.3, 1.46e-5); }, {0.1}, 0);
    adCheck("bulk d/dkb", [](const auto& v) { return ue::bulkResistance(15.0, 0.01, v[0], 3.0, -0.02); }, {2.3}, 0);
    adCheck("bulk d/dz0", [](const auto& v) { return ue::bulkResistance(15.0, v[0], 2.3, 3.0, 0.01); }, {0.02}, 0);
    adCheck("u* d/dU", [](const auto& v) { return ue::frictionVelocity(v[0], 10.0, 0.05, -0.01); }, {3.0}, 0);
    adCheck("macdonald d d/dlp", [](const auto& v) { return ue::macdonaldDisplacement(15.0, v[0]); }, {0.3}, 0);
    adCheck("macdonald z0 d/dlp", [](const auto& v) { return ue::macdonaldRoughness(15.0, v[0], -1.0); }, {0.3}, 0);
    adCheck("masson d/dU", [](const auto& v) { return ue::massonCanyonWind(v[0], 30.0, 15.0, 15.0, 8.0, 1.6, 0.0); }, {5.0}, 0);
    adCheck("doe2 d/dV", [](const auto& v) { return ue::doe2Convection(10.0, 0.0, v[0]); }, {2.0}, 0);
    adCheck("doe2 d/dT roof", [](const auto& v) { return ue::doe2Convection(v[0], 1.0, 2.0); }, {8.0}, 0);
    adCheck("cylinder d/dD", [](const auto& v) { return ue::cylinderConvection(2.0, v[0], 1.46e-5); }, {0.1}, 0);
    adCheck("leaf path d/dLAI", [](const auto& v) { return ue::leafPathResistanceGround(40.0, v[0], 0.05, 1.0); }, {3.0}, 0);
    adCheck("prata d/de", [](const auto& v) { return ue::prataLongwave(v[0], 293.0); }, {15.0}, 0);
    adCheck("sky T d/dL", [](const auto& v) { return ue::skyTemperature(v[0]); }, {340.0}, 0);
    adCheck("es d/dT", [](const auto& v) { return ue::saturationVapourPressure(v[0]); }, {300.0}, 0);
    adCheck("bb gs d/dA", [](const auto& v) { return ue::ballBerryStomatalConductance(v[0], 380.0, 1.0, 15.0, 42.4, 0.01, 9.0); }, {15.0}, 0);
    adCheck("sellers d/dθ", [](const auto& v) { return ue::sellersSoilResistance(v[0], 0.45); }, {0.2}, 0);
    adCheck("johansen k d/dθ", [](const auto& v) { return ue::johansenSoilThermal(0.45, v[0]).conductivity; }, {0.2}, 0);
    adCheck("johansen C d/dθ", [](const auto& v) { return ue::johansenSoilThermal(0.45, v[0]).volumetricCapacity; }, {0.2}, 0);
    adCheck("charnock d/dU", [](const auto& v) { return ue::charnockSolve(v[0], 10.0, 0.0, 1.5e-5).z0m; }, {6.0}, 0);
    // Ball–Berry solver: implicit derivative of Ci and gs w.r.t. Vcmax (A callback parameter) and ea.
    // The bisection value is only converged to 1e-6 ppm (was 0.01 ppm before 2026-12-08), so the finite difference is taken on the exact fixed point
    // (tolerance tightened through the params), and compared with a looser tolerance.
    const auto bbGs = [](const auto& v) {
        using T = std::decay_t<decltype(v[0])>;
        ue::BallBerryParams<T> p;
        p.ca = T(400.0); p.gb = T(1.0); p.ea = v[1]; p.ei = T(42.4); p.g0 = T(0.01); p.slope = T(9.0);
        p.maxIterations = 200; p.tolerance = 1.0e-11;
        const T vmax = v[0];
        return ue::ballBerrySolve([&](const T& ci) { return vmax * (ci - 40.0) / (ci + 400.0) - 1.0; }, p).gs;
    };
    adCheck("ballBerrySolve gs d/dVmax", bbGs, {60.0, 15.0}, 0, 1.0e-4);
    adCheck("ballBerrySolve gs d/dea", bbGs, {60.0, 15.0}, 1, 1.0e-4);
    // 2026-12-09 方法选项：新函数的 Ad 实例化。
    adCheck("brutsaert d/de", [](const auto& v) { return ue::brutsaertLongwave(v[0], 293.0); }, {15.0}, 0);
    adCheck("brutsaert d/dT", [](const auto& v) { return ue::brutsaertLongwave(15.0, v[0]); }, {293.0}, 0);
    adCheck("clearSky(brutsaert) d/de",
            [](const auto& v) { return ue::clearSkyLongwave(ue::LongwaveFallback::brutsaert, v[0], 293.0).value; }, {12.0}, 0);
    adCheck("clearSky(prata) d/dT",
            [](const auto& v) { return ue::clearSkyLongwave(ue::LongwaveFallback::prata, 12.0, v[0]).value; }, {290.0}, 0);
    adCheck("rule of thumb z0 d/dh", [](const auto& v) { return ue::urbanRoughnessRuleOfThumb(v[0]).z0m; }, {15.0}, 0);
    adCheck("urban(macdonald) d d/dlp",
            [](const auto& v) { return ue::urbanDisplacementRoughness(ue::UrbanRoughnessMethod::macdonald, 15.0, v[0], -1.0).displacement; },
            {0.3}, 0);
    adCheck("scope soil d/dLAI", [](const auto& v) { return ue::scopeSoilResistance(50.0, v[0], 30.0, 10.0); }, {3.0}, 0);
    adCheck("scope leaf d/dLAI", [](const auto& v) { return ue::scopeLeafResistance(50.0, v[0], 0.05, 1.0); }, {3.0}, 0);
    adCheck("scope leaf ground d/dLAI", [](const auto& v) { return ue::scopeLeafResistanceGround(50.0, v[0], 0.05, 1.0); }, {3.0}, 0);
    adCheck("sky angular d/dmu",
            [](const auto& v) { return ue::skyAngularRadiance(340.0, v[0], ue::SkyAngularModel::angular, 293.0); }, {0.4}, 0);
    adCheck("sky angular d/dL",
            [](const auto& v) { return ue::skyAngularRadiance(v[0], 0.4, ue::SkyAngularModel::angular, 293.0); }, {340.0}, 0);
    adCheck("sky angular d/dT",
            [](const auto& v) { return ue::skyAngularRadiance(340.0, 0.4, ue::SkyAngularModel::angular, v[0]); }, {293.0}, 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// 2026-12-09 方法选项：枚举工具与天空方向辐亮度归一化的单元检查。
// ---------------------------------------------------------------------------------------------------------------------
int unitFailures = 0, unitChecks = 0;
void expect(bool ok, const char* what)
{
    ++unitChecks;
    if (!ok) {
        ++unitFailures;
        std::printf("UNIT FAIL %s\n", what);
    }
}

template <class E>
void roundTrip()
{
    for (const auto* e = ue::OptionTraits<E>::names; e->text; ++e) {
        const auto parsed = ue::parseOption<E>(ue::optionName(e->value));
        expect(parsed.value == e->value && !parsed.fellBack && !parsed.alias, ue::optionKey<E>());
        const auto fromCode = ue::optionFromCode<E>(ue::optionCode(e->value));
        expect(fromCode.value == e->value && !fromCode.fellBack, ue::optionKey<E>());
    }
    const auto bad = ue::optionFromCode<E>(97);
    expect(bad.fellBack && bad.value == ue::optionRecommended<E>(), ue::optionKey<E>());
    expect(ue::optionCode(ue::optionRecommended<E>()) == ue::optionCode(ue::OptionTraits<E>::names[0].value), ue::optionKey<E>());
}

// ∫ L cosθ dΩ = 2π ∫₀¹ L(μ) μ dμ：[0, 1/S] 上 L 为常数（解析），[1/S, 1] 用复合 Simpson（20000 段）。
double skyIntegral(double lw, double airTemperature)
{
    const double muC = 1.0 / ue::kSkySecantMax;
    const auto L = [&](double mu) { return ue::skyAngularRadiance(lw, mu, ue::SkyAngularModel::angular, airTemperature); };
    double total = 2.0 * ue::kPi * L(0.5 * muC) * muC * muC / 2.0;
    const int n = 20000;
    const double h = (1.0 - muC) / n;
    double s = L(muC) * muC + L(1.0) * 1.0;
    for (int i = 1; i < n; ++i) {
        const double mu = muC + i * h;
        s += (i % 2 ? 4.0 : 2.0) * L(mu) * mu;
    }
    return total + 2.0 * ue::kPi * s * h / 3.0;
}

void unitTests()
{
    roundTrip<ue::StabilityCorrection>();
    roundTrip<ue::HeatRoughnessMethod>();
    roundTrip<ue::UrbanRoughnessMethod>();
    roundTrip<ue::LongwaveFallback>();
    roundTrip<ue::SkyAngularModel>();
    roundTrip<ue::CanopyResistanceNetwork>();
    roundTrip<ue::SoilBottomBoundary>();
    roundTrip<ue::SoilResistanceMethod>();
    roundTrip<ue::SoilThermalMethod>();
    roundTrip<ue::SoilHeatMethod>();
    roundTrip<ue::PhotosynthesisModel>();
    roundTrip<ue::DiffuseSplit>();
    roundTrip<ue::SoilEmissivityModel>();
    expect(ue::parseOption<ue::SoilEmissivityModel>("  Hapke ").value == ue::SoilEmissivityModel::hapke, "trim + case");
    expect(ue::optionRecommended<ue::SoilHeatMethod>() == ue::SoilHeatMethod::surface, "soilHeat default surface");
    expect(ue::optionRecommended<ue::DiffuseSplit>() == ue::DiffuseSplit::erbs, "diffuseSplit default erbs");
    // GPU 旧整数字段编码保持不变。
    expect(ue::optionCode(ue::SoilResistanceMethod::sellers) == 1 && ue::optionCode(ue::SoilThermalMethod::johansen) == 1 &&
               ue::optionCode(ue::SoilHeatMethod::depth) == 2 && ue::optionCode(ue::PhotosynthesisModel::md12) == 1,
           "legacy integer codes");
    for (const double lw : {340.0, 300.0, 450.0, 20.0, 250.0})
        for (const double t : {-1.0, 293.0, 250.0, 280.0}) {
            const double got = skyIntegral(lw, t);
            char what[96];
            std::snprintf(what, sizeof what, "sky normalisation L=%g T=%g: %.15g", lw, t, got);
            expect(std::abs(got - lw) <= 1.0e-9 * lw, what);
        }
    // isotropic 与 angular 半球积分一致、地平线有界（θ → 90° 与 cosθ = 1/S 相同）。
    expect(ue::skyAngularRadiance(340.0, 0.0, ue::SkyAngularModel::angular, 293.0) ==
               ue::skyAngularRadiance(340.0, 1.0 / ue::kSkySecantMax, ue::SkyAngularModel::angular, 293.0),
           "sky horizon bounded");
}

// option 行：option | key value | code fellBack alias（value "" 表示空串）。
bool optionLine(const std::string& inputs, const std::string& outputs, std::string& message)
{
    std::istringstream in(inputs);
    std::string key, value;
    in >> key >> value;
    if (value == "\"\"") value.clear();
    const auto r = ue::parseOptionByKey(key, value);
    const Vec want = parse(outputs);
    const Vec got{double(r.code), r.fellBack ? 1.0 : 0.0, r.alias ? 1.0 : 0.0};
    if (want.size() == 3 && got == want) return true;
    char buf[160];
    std::snprintf(buf, sizeof buf, "C++ %d %d %d", r.code, int(r.fellBack), int(r.alias));
    message = buf;
    return false;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: unified_exchange_check <vectors.txt> [relative tolerance]\n");
        return 2;
    }
    const double rel = argc > 2 ? std::atof(argv[2]) : 1.0e-12;
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    const auto fns = table();
    std::map<std::string, int> perFunction;
    int lines = 0, values = 0, failures = 0, absolute = 0;
    double worst = 0.0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto p1 = line.find('|'), p2 = line.find('|', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        const std::string name = trim(line.substr(0, p1));
        if (name == "option") {
            ++lines;
            ++perFunction[name];
            std::string message;
            if (!optionLine(line.substr(p1 + 1, p2 - p1 - 1), line.substr(p2 + 1), message)) {
                ++failures;
                std::printf("FAIL option [%s] expected [%s] %s\n", trim(line.substr(p1 + 1, p2 - p1 - 1)).c_str(),
                            trim(line.substr(p2 + 1)).c_str(), message.c_str());
            }
            continue;
        }
        const Vec args = parse(line.substr(p1 + 1, p2 - p1 - 1));
        const Vec want = parse(line.substr(p2 + 1));
        ++lines;
        const auto it = fns.find(name);
        if (it == fns.end()) {
            std::printf("FAIL unknown function %s\n", name.c_str());
            ++failures;
            continue;
        }
        ++perFunction[name];
        const Vec got = it->second(args);
        if (got.size() != want.size()) {
            std::printf("FAIL %s: %zu outputs, expected %zu\n", name.c_str(), got.size(), want.size());
            ++failures;
            continue;
        }
        for (size_t i = 0; i < got.size(); ++i) {
            ++values;
            bool usedAbs = false;
            if (!close(got[i], want[i], rel, usedAbs)) {
                ++failures;
                std::printf("FAIL %s [%s] out%zu: C++ %.17g Python %.17g\n", name.c_str(), trim(line.substr(p1 + 1, p2 - p1 - 1)).c_str(), i,
                            got[i], want[i]);
            } else if (usedAbs) {
                ++absolute;
            }
            if (std::isfinite(got[i]) && std::isfinite(want[i]) && want[i] != 0.0)
                worst = std::max(worst, std::abs(got[i] - want[i]) / std::abs(want[i]));
        }
    }
    std::printf("vectors: %d lines, %d values, %zu functions, %d failures (relative tolerance %.1e; %d values passed only via the 1e-13 absolute floor); worst relative difference %.3e\n",
                lines, values, perFunction.size(), failures, rel, absolute, worst);
    adTests();
    std::printf("Ad checks: %d, failures %d\n", adChecks, adFailures);
    unitTests();
    std::printf("unit checks (options, sky normalisation): %d, failures %d\n", unitChecks, unitFailures);
    return failures + adFailures + unitFailures;
}
