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
#include "shared/physics/physical_flow.h"
#include "shared/physics/energy_convergence.h"
#include "shared/physics/shortwave_split.h"
#include "shared/shader/physical_budget.h"
#include "shared/imaging/ground_albedo.h"
#include "shared/imaging/physics/soil_emissivity.h"
#include "shared/io/soil_moisture_input.h"
#include "shared/optics/bsm_soil.h"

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

// 统一交换公式的向量适配器、数值比较和单元检查只用于本程序。
namespace {

// 参考文件把枚举也保存为浮点数，读取时先就近取整再转为整数码。
int I(double x) { return static_cast<int>(std::lround(x)); }

// 把参考向量的名称映射到统一交换公式，参数和返回值都按向量文件的列序组织。
std::map<std::string, Fn> table()
{
    std::map<std::string, Fn> t;
    // 由高度和 Obukhov 尺度计算无量纲稳定度。
    t["zeta"] = [](const Vec& a) { return Vec{ue::zeta(a[0], a[1])}; };
    // 返回动量廓线的积分稳定度修正。
    t["psim"] = [](const Vec& a) { return Vec{ue::psim(a[0])}; };
    // 返回热量廓线的积分稳定度修正。
    t["psih"] = [](const Vec& a) { return Vec{ue::psih(a[0])}; };
    // 单独检查热量梯度函数，避免与积分修正混淆。
    t["phih"] = [](const Vec& a) { return Vec{ue::phih(a[0])}; };
    // 直接比较 Obukhov 长度的倒数，保留稳定度符号。
    t["inverse_obukhov"] = [](const Vec& a) { return Vec{ue::inverseObukhov(a[0], a[1], a[2], a[3], a[4])}; };
    // 以四个连续输入检查粗糙子层的修正项。
    t["phstar"] = [](const Vec& a) { return Vec{ue::phstar(a[0], a[1], a[2], a[3])}; };
    // 独立输出粗糙子层的阻力贡献。
    t["roughness_sublayer_resistance"] = [](const Vec& a) { return Vec{ue::roughnessSublayerResistance(a[0], a[1], a[2], a[3], a[4])}; };
    // 按冠层顶条件求热量扩散系数。
    t["canopy_top_kh"] = [](const Vec& a) { return Vec{ue::canopyTopKh(a[0], a[1], a[2], a[3], a[4])}; };
    // 检查热对流形成的特征速度。
    t["convective_velocity"] = [](const Vec& a) { return Vec{ue::convectiveVelocity(a[0], a[1], a[2])}; };
    // 合并给定风速与对流速度，覆盖低风速条件。
    t["effective_wind"] = [](const Vec& a) { return Vec{ue::effectiveWind(a[0], a[1])}; };
    // 比较空气运动黏度而非动力黏度。
    t["air_kinematic_viscosity"] = [](const Vec& a) { return Vec{ue::airKinematicViscosity(a[0], a[1])}; };
    // 独立计算 Yang 方案的热粗糙度参数。
    t["kb_yang2008"] = [](const Vec& a) { return Vec{ue::kbYang2008(a[0], a[1], a[2], a[3], a[4])}; };
    // 核对 Kanda 方案的三项输入组合。
    t["kb_kanda2007"] = [](const Vec& a) { return Vec{ue::kbKanda2007(a[0], a[1], a[2])}; };
    // 为光滑表面选择 Brutsaert 关系。
    t["kb_brutsaert_smooth"] = [](const Vec& a) { return Vec{ue::kbBrutsaertSmooth(a[0], a[1], a[2])}; };
    // 首列转地类码，其余连续参数传给热粗糙度分派函数。
    t["heat_roughness_kb"] = [](const Vec& a) { return Vec{ue::heatRoughnessKb(I(a[0]), a[1], a[2], a[3], a[4], a[5], a[6])}; };
    // 由动量粗糙度和热传输参数换算热粗糙度长度。
    t["heat_roughness"] = [](const Vec& a) { return Vec{ue::heatRoughness(a[0], a[1])}; };
    // 比较风速廓线给出的摩擦速度。
    t["friction_velocity"] = [](const Vec& a) { return Vec{ue::frictionVelocity(a[0], a[1], a[2], a[3])}; };
    // 将风速换算到目标高度再比较。
    t["wind_at_height"] = [](const Vec& a) { return Vec{ue::windAtHeight(a[0], a[1], a[2], a[3], a[4])}; };
    // 核对整体空气动力阻力而非分层阻力。
    t["bulk_resistance"] = [](const Vec& a) { return Vec{ue::bulkResistance(a[0], a[1], a[2], a[3], a[4])}; };
    // 将几何输入映射为建筑迎风面积指数。
    t["frontal_area_index"] = [](const Vec& a) { return Vec{ue::frontalAreaIndex(a[0], a[1], a[2], a[3])}; };
    // 独立比较 Macdonald 零平面位移。
    t["macdonald_displacement"] = [](const Vec& a) { return Vec{ue::macdonaldDisplacement(a[0], a[1])}; };
    // 核对形态模型给出的动量粗糙度。
    t["macdonald_roughness"] = [](const Vec& a) { return Vec{ue::macdonaldRoughness(a[0], a[1], a[2])}; };
    // 提取屋顶高度的风速。
    t["roof_wind"] = [](const Vec& a) { return Vec{ue::roofWind(a[0], a[1], a[2], a[3], a[4], a[5])}; };
    // 用街谷几何及来流条件检查 Masson 风速衰减。
    t["masson_canyon_wind"] = [](const Vec& a) { return Vec{ue::massonCanyonWind(a[0], a[1], a[2], a[3], a[4], a[5], a[6])}; };
    // 单独比较 TARP 自然对流项。
    t["tarp_natural_convection"] = [](const Vec& a) { return Vec{ue::tarpNaturalConvection(a[0], a[1])}; };
    // 第二列转整数类别，单独测算 DOE-2 强迫项。
    t["doe2_forced_term"] = [](const Vec& a) { return Vec{ue::doe2ForcedTerm(a[0], I(a[1]))}; };
    // 最后一列为离散类别，验证 DOE-2 合成换热系数。
    t["doe2_convection"] = [](const Vec& a) { return Vec{ue::doe2Convection(a[0], a[1], a[2], a[3], I(a[4]))}; };
    // 先比较圆柱绕流的无量纲努塞尔数。
    t["cylinder_nusselt"] = [](const Vec& a) { return Vec{ue::cylinderNusselt(a[0], a[1])}; };
    // 再比较圆柱表面的有量纲对流换热量。
    t["cylinder_convection"] = [](const Vec& a) { return Vec{ue::cylinderConvection(a[0], a[1], a[2])}; };
    // 以单叶尺度计算边界层阻力。
    t["leaf_boundary_resistance"] = [](const Vec& a) { return Vec{ue::leafBoundaryResistance(a[0], a[1])}; };
    // 核对冠层尺度对叶片边界层阻力的调整。
    t["canopy_leaf_boundary_resistance"] = [](const Vec& a) { return Vec{ue::canopyLeafBoundaryResistance(a[0], a[1], a[2])}; };
    // 单独取土壤到大气的传输路径阻力。
    t["soil_path_resistance"] = [](const Vec& a) { return Vec{ue::soilPathResistance(a[0], a[1], a[2])}; };
    // 按单位地面面积对照叶片路径阻力。
    t["leaf_path_resistance_ground"] = [](const Vec& a) { return Vec{ue::leafPathResistanceGround(a[0], a[1], a[2], a[3])}; };
    // 按单位叶面积对照同一类传输路径。
    t["leaf_path_resistance_per_leaf"] = [](const Vec& a) { return Vec{ue::leafPathResistancePerLeaf(a[0], a[1], a[2], a[3])}; };
    // 先对照 Prata 发射率，隔离温度四次方换算。
    t["prata_emissivity"] = [](const Vec& a) { return Vec{ue::prataEmissivity(a[0], a[1])}; };
    // 将 Prata 结果转为下行长波通量。
    t["prata_longwave"] = [](const Vec& a) { return Vec{ue::prataLongwave(a[0], a[1])}; };
    // 用单个气温输入检查 Swinbank 晴空长波。
    t["swinbank_longwave"] = [](const Vec& a) { return Vec{ue::swinbankLongwave(a[0])}; };
    // 检查未显式指定方法时的晴空长波入口。
    t["clear_sky_longwave"] = [](const Vec& a) { return Vec{ue::clearSkyLongwave(a[0], a[1])}; };
    // 由下行长波反解等效天空温度。
    t["sky_temperature"] = [](const Vec& a) { return Vec{ue::skyTemperature(a[0])}; };
    // 把等效天空温度换回长波通量。
    t["sky_longwave"] = [](const Vec& a) { return Vec{ue::skyLongwave(a[0])}; };
    // 比较给定温度下的饱和水汽压。
    t["saturation_vapour_pressure"] = [](const Vec& a) { return Vec{ue::saturationVapourPressure(a[0])}; };
    // 按叶片边界条件求叶面水汽压。
    t["leaf_surface_vapour_pressure"] = [](const Vec& a) { return Vec{ue::leafSurfaceVapourPressure(a[0], a[1], a[2], a[3])}; };
    // 核对叶面而非胞间的二氧化碳浓度。
    t["leaf_surface_co2"] = [](const Vec& a) { return Vec{ue::leafSurfaceCO2(a[0], a[1], a[2])}; };
    // 提取 Ball–Berry 基础导度关系的标量值。
    t["ball_berry_conductance"] = [](const Vec& a) { return Vec{ue::ballBerryConductance(a[0], a[1], a[2], a[3], a[4])}; };
    // 使用完整气孔参数组比较气孔导度。
    t["ball_berry_stomatal_conductance"] = [](const Vec& a) {
        return Vec{ue::ballBerryStomatalConductance(a[0], a[1], a[2], a[3], a[4], a[5], a[6])};
    };
    // 独立比较迭代前的胞间浓度目标。
    t["ball_berry_ci_target"] = [](const Vec& a) { return Vec{ue::ballBerryCiTarget(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])}; };
    // 用解析光合响应驱动闭环迭代，输出状态量、迭代数和两个布尔标志。
    t["ball_berry_solve"] = [](const Vec& a) {
        ue::BallBerryParams<double> p;
        p.ca = a[0]; p.gb = a[1]; p.ea = a[2]; p.ei = a[3]; p.g0 = a[4]; p.slope = a[5]; p.ciMinFraction = a[6];
        const double vmax = a[7], gamma = a[8], k = a[9], rd = a[10];
        const auto r = ue::ballBerrySolve([&](double ci) { return vmax * (ci - gamma) / (ci + k) - rd; }, p);
        return Vec{r.ci, r.cs, r.gs, r.a, r.es, r.rhs, double(r.iterations), r.converged ? 1.0 : 0.0, r.closed ? 1.0 : 0.0};
    };
    // 将摩尔导度转换为速度形式。
    t["molar_to_velocity"] = [](const Vec& a) { return Vec{ue::molarToVelocity(a[0], a[1])}; };
    // 反向换算为摩尔导度，核对单位转换。
    t["velocity_to_molar"] = [](const Vec& a) { return Vec{ue::velocityToMolar(a[0], a[1])}; };
    // 检查叶面水汽传输阻力的组合关系。
    t["vapour_resistance"] = [](const Vec& a) { return Vec{ue::vapourResistance(a[0], a[1], a[2], a[3])}; };
    // 由水分状态求 Sellers 土壤蒸发阻力。
    t["sellers_soil_resistance"] = [](const Vec& a) { return Vec{ue::sellersSoilResistance(a[0], a[1])}; };
    // Johansen 结果按导热率、体积热容量的顺序输出。
    t["johansen_soil_thermal"] = [](const Vec& a) {
        const auto s = ue::johansenSoilThermal(a[0], a[1]);
        return Vec{s.conductivity, s.volumetricCapacity};
    };
    // 保留土柱各层的完整向量，不只比较表层。
    t["soil_column_layers"] = [](const Vec& a) { return ue::soilColumnLayers(a[0], a[1], a[2]); };
    // 单独比较建筑内侧边界的表面通量。
    t["indoor_surface_flux"] = [](const Vec& a) { return Vec{ue::indoorSurfaceFlux(a[0], a[1])}; };
    // 由给定条件直接估计水面动量粗糙度。
    t["charnock_roughness"] = [](const Vec& a) { return Vec{ue::charnockRoughness(a[0], a[1])}; };
    // 迭代解以摩擦速度、动量粗糙度的顺序返回。
    t["charnock_solve"] = [](const Vec& a) {
        const auto w = ue::charnockSolve(a[0], a[1], a[2], a[3]);
        return Vec{w.ustar, w.z0m};
    };
    // 2026-12-09 方法选项：新函数（方法参数为整数编码，7 = 未知编码）。
    // 同时记录校验后的常数值和是否采用回退。
    t["constant_heat_roughness_kb"] = [](const Vec& a) {
        const auto r = ue::constantHeatRoughnessKb(a[0]);
        return Vec{r.value, r.fellBack ? 1.0 : 0.0};
    };
    // 返回城市经验比例法的位移高度和粗糙度。
    t["urban_roughness_rule_of_thumb"] = [](const Vec& a) {
        const auto r = ue::urbanRoughnessRuleOfThumb(a[0]);
        return Vec{r.displacement, r.z0m};
    };
    // 把首列整数转换为城市粗糙度方法并保留两个几何输出。
    t["urban_displacement_roughness"] = [](const Vec& a) {
        const auto r = ue::urbanDisplacementRoughness(static_cast<ue::UrbanRoughnessMethod>(I(a[0])), a[1], a[2], a[3]);
        return Vec{r.displacement, r.z0m};
    };
    // 对照旧阻力网络中的土壤支路。
    t["scope_soil_resistance"] = [](const Vec& a) { return Vec{ue::scopeSoilResistance(a[0], a[1], a[2], a[3])}; };
    // 对照旧阻力网络的叶片支路。
    t["scope_leaf_resistance"] = [](const Vec& a) { return Vec{ue::scopeLeafResistance(a[0], a[1], a[2], a[3])}; };
    // 将旧叶片支路折算到单位地面面积。
    t["scope_leaf_resistance_ground"] = [](const Vec& a) { return Vec{ue::scopeLeafResistanceGround(a[0], a[1], a[2], a[3])}; };
    // 以首列选择阻力网络并检查土壤支路。
    t["canopy_soil_resistance"] = [](const Vec& a) {
        return Vec{ue::canopySoilResistance(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    // 选择阻力网络后按叶面积返回叶片阻力。
    t["canopy_leaf_resistance_per_leaf"] = [](const Vec& a) {
        return Vec{ue::canopyLeafResistancePerLeaf(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    // 选择同一类网络后按地面面积返回叶片阻力。
    t["canopy_leaf_resistance_ground"] = [](const Vec& a) {
        return Vec{ue::canopyLeafResistanceGround(static_cast<ue::CanopyResistanceNetwork>(I(a[0])), a[1], a[2], a[3], a[4])};
    };
    // 核对 Brutsaert 晴空发射率。
    t["sky_emissivity_brutsaert1975"] = [](const Vec& a) { return Vec{ue::skyEmissivityBrutsaert1975(a[0], a[1])}; };
    // 对照 Brutsaert 给出的下行长波通量。
    t["brutsaert_longwave"] = [](const Vec& a) { return Vec{ue::brutsaertLongwave(a[0], a[1])}; };
    // 按首列选择缺测估算方法，同时返回通量及回退标志。
    t["clear_sky_longwave_method"] = [](const Vec& a) {
        const auto r = ue::clearSkyLongwave(static_cast<ue::LongwaveFallback>(I(a[0])), a[1], a[2]);
        return Vec{r.value, r.fellBack ? 1.0 : 0.0};
    };
    // 第三列为角度模型编码，输出指定方向的天空辐亮度。
    t["sky_angular_radiance"] = [](const Vec& a) {
        return Vec{ue::skyAngularRadiance(a[0], a[1], static_cast<ue::SkyAngularModel>(I(a[2])), a[3])};
    };
    return t;
}

// 按空白切分数值列，允许 strtod 识别非有限值。
Vec parse(const std::string& text)
{
    Vec out;
    std::istringstream in(text);
    std::string token;
    while (in >> token) out.push_back(std::strtod(token.c_str(), nullptr));
    return out;
}

// 剥离字段两端的空格、制表符和回车，空白行返回空串。
std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r");
    const auto b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// 成对处理非有限值，有限值先比较相对误差，再允许 1e-13 的绝对误差。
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

// 对选定输入播种导数，检查前向值以及自适应步长中心差分。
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

// 逐个覆盖稳定度、阻力和耦合交换公式的可微分支。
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
// 独立累积单元检查计数与失败信息，不阻断后续向量。
void expect(bool ok, const char* what)
{
    ++unitChecks;
    if (!ok) {
        ++unitFailures;
        std::printf("UNIT FAIL %s\n", what);
    }
}

// 测调度约束而不是要求不同空间离散、方法或收敛速度产生相同结果。
void physicalFlowTests()
{
    using namespace physical_flow;
    std::string events;
    const bool finished = forEnergyNodes(2, 6, [&](int node) {
        return runEnergyStep([&] { events += 'S'; return node != 4; }, [&] {
            const bool converged = couple(3, [&](int pass) {
                events += 'I';
                return node == 2 && pass == 0;
            }, [&] { events += 'F'; });
            expect(converged == (node == 2), "convergence differs from stage success");
        }, [&] { events += 'C'; });
    });
    expect(!finished && events == "SIFCSIIIFCS", "early exit / budget exhaustion: final evaluation then one commit; bad input stops");
    events.clear();
    expect(!runEnergyStep([] {}, [] { return false; }, [&] { events += 'C'; }) && events.empty(),
           "failed solve cannot advance history");
    expect(!runTransfer([&] { events += 'P'; }, [&] { events += 'T'; return false; }, [&] { events += 'O'; }) && events == "PT",
           "failed transport cannot publish observations");
    events.clear();
    forBands(2, [&](std::size_t) {
        runTransfer([&] { events += 'P'; }, [&] { events += 'T'; }, [&] { events += 'O'; });
    });
    expect(events == "PTOPTO", "one ordered observation per band");
    expect(streamBudgetResidual(390., 150., 200., 30., 10., 20.) == 0., "net + sources - sensible - latent - storage - sinks");
    expect(streamBudgetResidual(140.f, 170.f, -30.f, 0.f, 0.f, 0.f) == 0.f, "condensation adds heat");
    namespace sw = shortwave_split;
    const auto fixed = sw::split(sw::kModeFixed, 0.f, 300.f, 30.f, 150, 225.f, 75.f);
    const auto measured = sw::split(sw::kModeErbs, 0.f, 300.f, 30.f, 150, 225.f, 75.f);
    const auto night = sw::split(sw::kModeErbs, 0.8f, 0.f, 95.f, 150, -1.f, -1.f);
    expect(fixed.directFraction == 0.f && measured.directFraction == .75f && night.directFraction == 0.f,
           "fixed zero / measured pair / missing low-sun fallback");
    expect(std::abs(sw::erbsDiffuseFraction(0.5) - 0.65915) < 1e-12, "Erbs intermediate branch");
    expect(groundAlbedoLevel(0.02f) == 0 && groundAlbedoLevel(0.8f) == 156 && groundAlbedoLevel(0.81f) == -1,
           "dry soil albedo raster endpoints");
    const std::vector<float> dry{0.8f, std::nextafter(0.8f, 1.f), 0.93f, 1.f, 1.01f,
                                 std::numeric_limits<float>::quiet_NaN()};
    expect(std::isnan(pixelSoilDryAt(nullptr, 0)) && std::isnan(pixelSoilDryAt(&dry, dry.size())), "absent dry override");
    expect(std::isnan(pixelSoilDryAt(&dry, 0)) && pixelSoilDryAt(&dry, 1) == dry[1], "dry override lower float boundary");
    expect(pixelSoilDryAt(&dry, 2) == dry[2] && pixelSoilDryAt(&dry, 3) == 1., "dry override valid range");
    expect(std::isnan(pixelSoilDryAt(&dry, 4)) && std::isnan(pixelSoilDryAt(&dry, 5)), "invalid dry override uses class");
    using stream_engine::EnergyConvergence;
    const auto decision = [](int failed) {
        return stream_engine::classifyEnergyConvergenceRobust(failed, 200, 0.5);
    };
    expect(decision(1).status == EnergyConvergence::Passed, "0.5% failed passes");
    expect(decision(2).status == EnergyConvergence::Warning && !decision(2).exceededMaximum, "1% warning without excess");
    expect(decision(100).status == EnergyConvergence::Warning && !decision(100).exceededMaximum, "at maximum warning");
    expect(decision(101).status == EnergyConvergence::Warning && decision(101).exceededMaximum, "above maximum flagged");
    namespace sm = stream_engine::soil_input;
    const auto rejected = [](auto check) {
        try { check(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    expect(sm::legacy(nullptr) && !sm::legacy("m3/m3"), "only unmarked 3D inputs are legacy");
    expect(rejected([] { sm::legacy("%"); }), "no alternative unit tags");
    expect(sm::fraction(0, false, "SMC") == 0 && sm::fraction(1, false, "SMC") == 1, "valid volumetric endpoints");
    expect(sm::fraction(25, true, "legacy test SMC") == sm::fraction(0.25, false, "SMC"), "legacy migration happens once");
    expect(rejected([] { sm::fraction(25, false, "SMC"); }) && rejected([] { sm::fraction(101, true, "SMC"); }), "invalid volumetric input");
    expect(rejected([] { sm::fraction(-0.1, false, "SMC"); }) && rejected([] { sm::parse("25%", "SMC"); }), "no negative or percent strings");
    expect(leafoptics::normalizeSoilMoisture(0.25f) == 0.25f && leafoptics::normalizeSoilMoisture(25.f) == 0.05f, "BSM never decodes percent");
    expect(leafoptics::normalizeSoilMoisture(0.f) == 0.05f && leafoptics::normalizeSoilMoisture(1.f) == 0.55f, "BSM physical clipping");
    expect(soilWetWeight(25.) == 0. && std::abs(soilWetWeight(0.25) - (1. - std::exp(-0.8))) < 1e-12, "thermal weights use fractions only");
}

// 逐项检查选项的名称与编号往返，并要求未知编码回退到推荐项。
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
    // 固定长波通量和气温，只让天顶角余弦随积分节点变化。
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

// 核对方法选项兼容性、默认值及天空长波积分归一化。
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

// 读取参考向量并调度公式、导数和方法选项检查，汇总失败数。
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
    physicalFlowTests();
    std::printf("unit checks (options, sky normalisation, physical flow): %d, failures %d\n", unitChecks, unitFailures);
    return failures + adFailures + unitFailures;
}
