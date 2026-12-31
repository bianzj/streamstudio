// ==========================================================================
// 文件：tirt_parity_check.cpp
// 功能：把引擎的冠层闭合与 TiRT（Python）的参考值逐项对照；独立可执行目标 stream_tirt_parity_check。
// 对照内容（参考文件 tests/stream/data/tirt_parity_t1.txt，由 tools/tirt-parity/generate_t1.py 生成）：
//   1. case 行：四组分比例、热红外有效发射率权重、方向反射率、热红外多次散射项、短波多次散射项
//      —— 垄行、树冠走 physics/structured_canopy；均质冠层走引擎原有的 canopy / radiosity（hom3），
//      同时用 structured_canopy 的通用比例函数再算一遍均质冠层，两条路径都要与 TiRT 一致
//   2. gap 行：垄行、树冠的方向间隙率
//   3. hemi 行：垄行覆盖/开阔土壤的半球间隙
//   4. 查找表：RowHemisphere 插值与精确计算的差（只报告，按较宽的容差判定）
//   5. eb 行（T2，tests/stream/data/tirt_parity_t2.txt）：垄行、树冠能量平衡的辐射收支——场景权重
//      （光照土壤份额、光照叶面积）、各组分短波吸收与 PAR、短波反照率、各组分长波吸收；
//      通量按相对差 |差|/max(1,|参考值|) 比，长波用 TiRT 的 σ = 5.67e-8（引擎缺省 CODATA 值，只差一个比例）
// 用法：stream_tirt_parity_check <tirt_parity_t1.txt> [tirt_parity_t2.txt ...] [容差，缺省 1e-9]
// 退出码：超出容差的检查项个数（0 = 全部通过）；参考文件打不开或全部文件合起来没有算例时返回 1000。
// 防空跑（2026-12-06，审计 A5）：参考文件里标签不认识、或列数与该标签不符的数据行，以及一个参考文件里一行都没有
//   被检查（只有注释 / spectrum 行）时，各记一次失败（检查项 "reference format: ..."），并打印文件名与行号。
//   这样参考文件改了列布局而检查程序没跟着改时，不会因为行被静默跳过而“0 失败”通过。
// 说明：只比无量纲量。引擎的 Planck 常数与 TiRT 不同，亮温不在这里比。
// 2026-12-08 公式统一：T5 的 uaero（城市空气动力阻抗）与 uenv（围护结构传导，室内边界改 Robin）两组标为
//   “2026-12-08 公式统一后有意偏离 TiRT”，只报告差值、不计失败；辐射部分（比例、权重、反射率、短波 / 长波吸收）仍按 1e-9 对照。
// ==========================================================================

#include "../../shared/imaging/physics/canopy.h"
#include "../../shared/imaging/physics/radiosity.h"
#include "../../shared/imaging/physics/structured_canopy.h"
#include "../../shared/imaging/physics/urban.h"
#include "../../shared/imaging/physics/terrain_cones.h"
#include "../../pixeleb/cone_energy.h"
#include "../../pixeleb/structured_shortwave.h"
#include "../../pixeleb/urban_energy.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace stream;

// 参考读取、结构配置和误差计数不暴露给生产求解器。
namespace {

// 每个检查组独立保存最大偏差、位置和失败次数，并标记仅供参考的项目。
struct Tally {
    double worst = 0.0;
    long long checks = 0, failures = 0;
    std::string where;
    // 2026-12-08 公式统一：被统一公式替换掉的关系（城市空气动力阻抗、围护结构室内边界）有意偏离 TiRT，
    // 这些检查组只报告差值，不计入失败（见 docs/stream.md“TiRT 对照”）。
    bool informational = false;
};

std::map<std::string, Tally> tallies;
double tolerance = 1e-9;
constexpr const char* kIntentionalDeviation = "2026-12-08 公式统一后有意偏离 TiRT";

// 用指定或全局绝对阈值统计偏差；两个 NaN 相等，其他非有限组合记极大差异。
void check(const std::string& name, double actual, double expected, const std::string& where, double limit = -1.0)
{
    Tally& tally = tallies[name];
    const double difference = std::isfinite(actual) && std::isfinite(expected) ? std::abs(actual - expected)
                                                                               : (std::isnan(actual) && std::isnan(expected) ? 0.0 : 1e300);
    ++tally.checks;
    if (difference > tally.worst) { tally.worst = difference; tally.where = where; }
    if (difference > (limit > 0.0 ? limit : tolerance)) ++tally.failures;
}

// 参考文件格式问题（未知标签、列数不符、整个文件没有被检查的行）：直接记一次失败并打印位置。
void formatFailure(const std::string& name, const std::string& where)
{
    Tally& tally = tallies["reference format: " + name];
    ++tally.checks;
    ++tally.failures;
    tally.worst = 1e300;
    if (tally.where.empty()) tally.where = where;
    std::fprintf(stderr, "reference format: %s: %s\n", name.c_str(), where.c_str());
}

// 有量纲的通量（W m-2、μmol m-2 s-1）按相对差比：|差| / max(1, |参考值|)。
// informational = true：该组为“2026-12-08 公式统一后有意偏离 TiRT”，只报告差值，不计失败。
void checkRelative(const std::string& name, double actual, double expected, const std::string& where, bool informational = false)
{
    Tally& tally = tallies[name + " [relative]"];
    tally.informational = tally.informational || informational;
    const double difference = std::isfinite(actual) && std::isfinite(expected)
        ? std::abs(actual - expected) / std::max(1.0, std::abs(expected))
        : (std::isnan(actual) && std::isnan(expected) ? 0.0 : 1e300);
    ++tally.checks;
    if (difference > tally.worst) { tally.worst = difference; tally.where = where; }
    if (difference > tolerance) ++tally.failures;
}

// TiRT 的 10 nm 光谱分组（tirteb_radiation._spectral_groups：最后一组只有 2400 nm 一个波段），太阳谱均匀，
// PAR 光量子系数用 TiRT 的常数（引擎 makeSolarBins 的分组与 CODATA 常数不同，这里只比算法）。
SolarBins tirtSolarBins()
{
    SolarBins bins;
    constexpr double photons = 1e-3 / (6.02214e23 * 6.6262e-34 * 299792458.0);
    for (int start = 0; start < kSpectralCount; start += 10) {
        const int end = std::min(start + 10, kSpectralCount);
        const double wavelength = 400.0 + 0.5 * (start + end - 1);
        bins.range.push_back({start, end});
        bins.direct.push_back(end - start);
        bins.diffuse.push_back(end - start);
        bins.photon.push_back(wavelength >= 400.0 && wavelength <= 700.0 ? wavelength * photons : 0.0);
        bins.directTotal += end - start;
        bins.diffuseTotal += end - start;
    }
    return bins;
}

// 按参考文件中的结构类型和几何参数构造冠层描述。
CanopyStructure makeStructure(int kind, const double s[3], double base, double azimuth)
{
    CanopyStructure structure;
    if (kind == 1) {
        structure.kind = CanopyKind::Row;
        structure.rowWidth = s[0];
        structure.rowBlank = s[1];
        structure.rowHeight = s[2];
        structure.rowAzimuth = azimuth;
    } else if (kind == 2) {
        structure.kind = CanopyKind::Crown;
        structure.crownDensity = s[0];
        structure.crownVertical = s[1];
        structure.crownHorizontal = s[2];
        structure.crownBase = base < 0.0 ? s[1] : base;  // TiRT: base None -> vertical semiaxis
    }
    return structure;
}

}  // namespace

// 逐行分派参考向量，按组汇总最差偏差并区分有意差异与失败。
int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: stream_tirt_parity_check <tirt_parity_tN.txt>... [tolerance]\n");
        return 1000;
    }
    // 参数：任意个参考文件，外加可选的一个数值容差（缺省 1e-9）。
    std::vector<std::string> files;
    for (int index = 1; index < argc; ++index) {
        char* end = nullptr;
        const double value = std::strtod(argv[index], &end);
        if (end && *end == '\0' && end != argv[index]) tolerance = value;
        else files.push_back(argv[index]);
    }
    const char* kindNames[] = {"hom", "row", "crown"};
    long long cases = 0;
    std::vector<std::array<double, 12>> rowCases;  // lai hotspot w b h azimuth vza vaa sza saa leafE soilE
    std::map<std::string, std::vector<float>> spectra;  // T2: per-10-nm-group leaf / soil spectra
    const SolarBins solarBins = tirtSolarBins();
    for (const auto& file : files) {
    std::ifstream input(file);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", file.c_str());
        return 1000;
    }
    long long fileRows = 0, lineNumber = 0;  // 本文件被检查的数据行数（防空跑）
    for (std::string line; std::getline(input, line);) {
        ++lineNumber;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream stream(line);
        std::string tag;
        stream >> tag;
        if (tag == "spectrum") {
            std::string name;
            stream >> name;
            auto& values = spectra[name];
            values.clear();  // T2 and T3b carry the same spectra; the last file wins
            for (double value; stream >> value;) values.push_back(static_cast<float>(value));
            continue;
        }
        std::vector<double> v;
        for (double value; stream >> value;) v.push_back(value);
        if (tag == "cones" && v.size() == 33) {
            // T3b：统计锥复合地形上的四组分有效发射率（run._surface_result terrain）与方向反射率（optical_terrain_standard）。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], hotspot = v[2], s[3] = {v[3], v[4], v[5]}, base = v[6], azimuth = v[7];
            const int count = static_cast<int>(v[8]);
            std::vector<ConeShape> shapes;
            for (int k = 0; k < count; ++k) shapes.push_back({v[9 + 3 * k], v[10 + 3 * k], v[11 + 3 * k]});
            const double vza = v[18], vaa = v[19], sza = v[20], saa = v[21], leafE = v[22], soilE = v[23];
            const double rho = v[24], tau = v[25], soil = v[26], diffuse = v[27];
            const ConeTerrain terrain(shapes);
            ConeCanopy canopy;
            canopy.structure = makeStructure(kind, s, base, azimuth);
            canopy.lai = lai;
            canopy.hotspot = hotspot;
            const std::string name = std::string(kindNames[kind]) + " cones";
            const std::string where = name + " shapes " + std::to_string(count) + " h " + std::to_string(shapes[0].height) +
                                      " vza " + std::to_string(vza) + " vaa " + std::to_string(vaa) + " sza " + std::to_string(sza) +
                                      " saa " + std::to_string(saa);
            const auto w = coneThermalWeights(terrain, canopy, leafE, soilE, vza, vaa, sza, saa);
            for (int k = 0; k < 4; ++k) check(name + " thermal weights (run._surface_result)", w[k], v[28 + k], where);
            check(name + " reflectance (optical_terrain_standard)",
                  coneReflectance(terrain, canopy, rho, tau, soil, vza, vaa, sza, saa, diffuse, true), v[32], where);
            ++cases;
        } else if (tag == "conegeo" && v.size() == 5 + 4 * 13 + 169) {
            const ConeShape shape{v[0], v[1], v[2]};
            const ConeEnergyGeometry g = coneEnergyGeometry(shape, v[3], v[4]);
            const std::string where = "conegeo h " + std::to_string(v[0]) + " sza " + std::to_string(v[3]);
            for (int k = 0; k < 13; ++k) {
                check("cone energy geometry: area", g.area[k], v[5 + k], where);
                check("cone energy geometry: direct", g.direct[k], v[18 + k], where);
                check("cone energy geometry: sky", g.sky[k], v[31 + k], where);
                check("cone energy geometry: visibility", g.visibility[k], v[44 + k], where);
            }
            for (int i = 0; i < 13; ++i)
                for (int j = 0; j < 13; ++j) check("cone energy geometry: exchange factors", g.factors[i][j], v[57 + 13 * i + j], where);
            ++cases;
        } else if (tag == "coneeb" && v.size() == 42) {
            // T3b：统计锥复合地形的能量平衡辐射收支（terrain_energy.flux_weights / prepare_shortwave / prepare_longwave）。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], s[3] = {v[2], v[3], v[4]}, base = v[5], azimuth = v[6];
            const ConeShape shape{v[7], v[8], v[9]};
            const double sza = v[10], saa = v[11], rin = v[12], diffuse = v[13], leafE = v[14], soilE = v[15], sky = v[16];
            const std::string name = std::string(kindNames[kind]) + " cone eb";
            const std::string where = name + " lai " + std::to_string(lai) + " h " + std::to_string(shape.height) + " d " +
                                      std::to_string(shape.density) + " sza " + std::to_string(sza) + " saa " + std::to_string(saa);
            ConeRadiation radiation;
            buildConeRadiation(radiation, shape, makeStructure(kind, s, base, azimuth), lai, nullptr, sza, saa);
            for (int k = 0; k < 4; ++k) check(name + " flux weights", radiation.weights[k], v[21 + k], where);
            const auto& rho = spectra["leafrho"];
            const auto& tau = spectra["leaftau"];
            const auto& soil = spectra["soilrho"];
            if (rho.size() == solarBins.size() && tau.size() == rho.size() && soil.size() == rho.size()) {
                const ShortwaveAbsorption a = coneShortwave(radiation, solarBins, rho, tau, soil, rin, diffuse, sza);
                const double values[13] = {a.soilDirect, a.leafDirect, a.soilDiffuseSun, a.soilDiffuseShade, a.leafDiffuseSun,
                                           a.leafDiffuseShade, a.soilMean, a.leafMean, a.parLeafDirect, a.parLeafDiffuse,
                                           a.parLeafDiffuseSun, a.parLeafDiffuseShade, a.albedo};
                for (int k = 0; k < 12; ++k) checkRelative(name + " shortwave absorption", values[k], v[25 + k], where);
                check(name + " shortwave albedo", values[12], v[37], where);
            } else {
                check("cone eb spectra present", 0.0, 1.0, where);
            }
            const auto longwave = coneLongwave(radiation, leafE, soilE, sky, v[17], v[18], v[19], v[20], 5.67e-8);
            for (int k = 0; k < 4; ++k) checkRelative(name + " longwave absorption", longwave[k], v[38 + k], where);
            // The energy balance uses the linear form (engine sigma); it must equal the direct evaluation.
            const ConeLongwaveLinear linear(radiation);
            const auto direct = coneLongwave(radiation, leafE, soilE, sky, v[17], v[18], v[19], v[20]);
            const auto fast = linear.absorbed(leafE, soilE, sky, v[17], v[18], v[19], v[20]);
            for (int k = 0; k < 4; ++k) checkRelative("cone eb longwave, linear form vs direct", fast[k], direct[k], where);
            ++cases;
        } else if ((tag == "usw" && v.size() == 44) || (tag == "ulw" && v.size() == 37)) {
            // T5：城市能量平衡的短波 / 长波吸收（urban_energy.shortwave_inputs / longwave_inputs）。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], hotspot = v[2], s[3] = {v[3], v[4], v[5]}, base = v[6], azimuth = v[7];
            const CanopyStructure structure = makeStructure(kind == 2 ? 1 : kind == 3 ? 2 : 0, s, base, azimuth);
            const CanopyNodes nodes = structure.structured() && lai > 0.0 ? structuredNodes(structure, lai) : CanopyNodes{};
            UrbanEnergySetup setup;
            setup.building.length = v[8]; setup.building.width = v[9]; setup.building.height = v[10];
            setup.building.density = v[11]; setup.building.azimuth = v[12];
            setup.canopy.lai = kind == 0 ? 0.0 : lai;
            setup.canopy.hotspot = hotspot;
            setup.canopy.structure = &structure;
            setup.canopy.nodes = &nodes;
            setup.exchange = urbanWallExchange(setup.building, 0.0);
            const double sza = v[13], saa = v[14];
            const bool lit = v[15] != 0.0;
            const char* names[] = {"bare", "hom", "row", "crown"};
            const std::string where = std::string(names[kind]) + " building " + std::to_string(v[8]) + "x" + std::to_string(v[9]) + "x" +
                                      std::to_string(v[10]) + " d " + std::to_string(v[11]) + " sza " + std::to_string(sza) +
                                      " saa " + std::to_string(saa) + (lit ? " lit" : " unlit");
            if (tag == "usw") {
                const double rin = v[16], diffuse = v[17];
                setup.roofReflectance = v[18]; setup.wallReflectance = v[19]; setup.streetReflectance = v[20];
                std::vector<double> beam(kSpectralCount, rin * (1.0 - diffuse) / kSpectralCount),
                    sky(kSpectralCount, rin * diffuse / kSpectralCount), photon(kSpectralCount, 0.0);
                constexpr double photons = 1e-3 / (6.02214e23 * 6.6262e-34 * 299792458.0);
                std::vector<float> rho1(kSpectralCount), tau1(kSpectralCount);
                const auto& rho = spectra["leafrho"];
                const auto& tau = spectra["leaftau"];
                for (int nm = 0; nm < kSpectralCount; ++nm) {
                    const double wavelength = 400.0 + nm;
                    photon[nm] = wavelength <= 700.0 ? wavelength * photons : 0.0;
                    rho1[nm] = rho.empty() ? 0.0f : rho[std::min<size_t>(nm / 10, rho.size() - 1)];
                    tau1[nm] = tau.empty() ? 0.0f : tau[std::min<size_t>(nm / 10, tau.size() - 1)];
                }
                const UrbanShortwave sw = urbanShortwave(setup, beam, sky, photon, rho1, tau1, sza, saa, lit);
                for (int k = 0; k < 8; ++k) {
                    checkRelative("urban shortwave direct", sw.direct[k], v[21 + k], where);
                    checkRelative("urban shortwave diffuse", sw.diffuse[k], v[29 + k], where);
                }
                checkRelative("urban leaf PAR", sw.parDirect, v[37], where);
                checkRelative("urban leaf PAR", sw.parSun, v[38], where);
                checkRelative("urban leaf PAR", sw.parShade, v[39], where);
                check("urban street-canopy flux weights", sw.soilSunlitFraction, v[40], where);
                check("urban street-canopy flux weights", sw.laiSunlit, v[41], where);
                checkRelative("urban shortwave escaped / incoming", sw.escaped, v[42], where);
                checkRelative("urban shortwave escaped / incoming", sw.incoming, v[43], where);
            } else {
                const double sky = v[16];
                setup.leafEmissivity = v[17]; setup.streetEmissivity = v[18]; setup.wallEmissivity = v[19]; setup.roofEmissivity = v[20];
                std::array<double, 8> temperatures;
                for (int k = 0; k < 8; ++k) temperatures[k] = v[21 + k];
                const auto lw = urbanLongwave(setup, sky, temperatures, sza, saa, lit, 5.67e-8);
                for (int k = 0; k < 8; ++k) checkRelative("urban longwave absorption", lw[k], v[29 + k], where);
            }
            ++cases;
        } else if (tag == "uaero" && v.size() == 19) {
            // 2026-12-08 公式统一（规范 §1.3、§1.6、§1.7）：城市阻抗改为 Macdonald d/z0、DOE-2 屋面 / 墙面、路面对数律 + Kanda kB⁻¹，
            // 有意偏离 TiRT aerodynamic.py 的城市分支：只报告差值（屋面 = ΔT=0 的 DOE-2 参考阻抗，街谷 = 路面阻抗）。
            UrbanEnergySetup setup;
            setup.building.length = v[0]; setup.building.width = v[1]; setup.building.height = v[2]; setup.building.density = v[3];
            setup.canopy.lai = v[4];
            const double inverse = v[12] != 0.0 ? 1.0 / v[12] : 0.0;
            const std::string where = "aero building h " + std::to_string(v[2]) + " lai " + std::to_string(v[4]) + " L " +
                                      std::to_string(v[12]) + " H " + std::to_string(v[13]) + " u " + std::to_string(v[8]);
            const auto r = urbanResistances(setup, v[7], v[5], v[6], 0.05, 400.0, v[8], v[9], v[14], inverse, v[13]);
            const std::string group = std::string("urban aerodynamic resistances (") + kIntentionalDeviation + ")";
            checkRelative(group, r.roof, v[15], where, true);
            checkRelative(group, r.street, v[16], where, true);
            checkRelative(group, r.leaf, v[17], where, true);
            checkRelative(group, r.ustar, v[18], where, true);
            ++cases;
        } else if (tag == "uenv" && v.size() == 15) {
            // 2026-12-08 公式统一（规范 §1.18）：室内边界 Dirichlet → Robin（h_in = 7.69），有意偏离 TiRT：只报告差值。
            std::vector<double> next;
            const double flux = envelopeFlux(v[0], {v[1], v[2], v[3], v[4]}, v[5], v[6], v[7], v[8], v[9], 3, &next);
            const std::string where = "envelope T " + std::to_string(v[0]) + " dt " + std::to_string(v[5]);
            const std::string suffix = std::string(" (") + kIntentionalDeviation + ")";
            checkRelative("urban envelope conduction" + suffix, flux, v[10], where, true);
            for (int k = 0; k < 4 && k < static_cast<int>(next.size()); ++k)
                checkRelative("urban envelope profile" + suffix, next[k], v[11 + k], where, true);
            ++cases;
        } else if (tag == "urban" && v.size() == 37) {
            // T4：城市 8 组分有效发射率（TiRT run._surface_result 端到端）与方向反射率。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], hotspot = v[2], s[3] = {v[3], v[4], v[5]}, base = v[6], azimuth = v[7];
            UrbanBuilding building;
            building.length = v[8]; building.width = v[9]; building.height = v[10]; building.density = v[11];
            building.azimuth = v[12];
            const double vza = v[13], vaa = v[14], sza = v[15], saa = v[16];
            const double leafE = v[17], streetE = v[18], wallE = v[19], roofE = v[20], rho = v[21], tau = v[22];
            const double roofRho = v[23], wallRho = v[24], streetRho = v[25], diffuse = v[26];
            const bool sunlit = v[27] != 0.0;
            const char* names[] = {"bare", "hom", "row", "crown"};
            const std::string name = std::string("urban ") + names[kind];
            const std::string where = name + " building " + std::to_string(building.length) + "x" + std::to_string(building.width) +
                                      "x" + std::to_string(building.height) + " d " + std::to_string(building.density) +
                                      " lai " + std::to_string(lai) + " vza " + std::to_string(vza) + " vaa " + std::to_string(vaa) +
                                      " sza " + std::to_string(sza) + " saa " + std::to_string(saa);
            const CanopyStructure structure = makeStructure(kind == 2 ? 1 : kind == 3 ? 2 : 0, s, base, azimuth);
            const CanopyNodes nodes = structure.structured() ? structuredNodes(structure, lai) : CanopyNodes{};
            UrbanCanopy canopy;
            canopy.lai = kind == 0 ? 0.0 : lai;
            canopy.hotspot = hotspot;
            canopy.structure = &structure;
            canopy.nodes = &nodes;
            const auto w = urbanThermalWeights(building, canopy, leafE, streetE, wallE, roofE, vza, vaa, sza, saa);
            for (int k = 0; k < 8; ++k) check(name + " thermal weights (run._surface_result)", w[k], v[28 + k], where);
            check(name + " reflectance (urban_directional_reflectance)",
                  urbanReflectance(building, canopy, roofRho, wallRho, streetRho, rho, tau, vza, vaa, sza, saa, diffuse, sunlit),
                  v[36], where);
            ++cases;
        } else if (tag == "slope" && v.size() == 25) {
            // T3：坡面上的垄行、树冠：四组分有效发射率权重（TiRT run._surface_result 端到端）与方向反射率。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], hotspot = v[2], s[3] = {v[3], v[4], v[5]}, base = v[6], azimuth = v[7];
            const double slope = v[8], aspect = v[9], vza = v[10], vaa = v[11], sza = v[12], saa = v[13];
            const double leafE = v[14], soilE = v[15], rho = v[16], tau = v[17], soil = v[18], diffuse = v[19];
            const std::string name = std::string(kindNames[kind]) + " slope";
            const std::string where = "slope " + std::to_string(slope) + "/" + std::to_string(aspect) + " lai " + std::to_string(lai) +
                                      " vza " + std::to_string(vza) + " vaa " + std::to_string(vaa) + " sza " + std::to_string(sza) +
                                      " saa " + std::to_string(saa);
            const CanopyStructure structure = makeStructure(kind, s, base, azimuth);
            const CanopyNodes nodes = structuredNodes(structure, lai);
            const auto w = structuredSlopeThermalWeights(structure, nodes, lai, hotspot, leafE, soilE, soilE, vza, vaa, sza, saa,
                                                         slope, aspect);
            for (int k = 0; k < 4; ++k) check(name + " thermal weights (run._surface_result)", w[k], v[20 + k], where);
            check(name + " reflectance (optical.reflectance)",
                  structuredSlopeReflectance(structure, nodes, lai, hotspot, rho, tau, soil, vza, vaa, sza, saa, slope, aspect,
                                             diffuse, true),
                  v[24], where);
            ++cases;
        } else if (tag == "eb" && v.size() == 39) {
            // T2：能量平衡的辐射收支（场景权重、短波吸收、长波吸收）。
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], s[3] = {v[2], v[3], v[4]}, azimuth = v[5], sza = v[6], saa = v[7];
            const bool sunlit = v[8] != 0.0;
            const double rin = v[9], diffuse = v[10], leafE = v[11], soilE = v[12], sky = v[13];
            const std::string name = std::string(kindNames[kind]) + " eb";
            const std::string where = "eb lai " + std::to_string(lai) + " sza " + std::to_string(sza) + " saa " + std::to_string(saa);
            const CanopyStructure structure = makeStructure(kind, s, -1.0, azimuth);
            const CanopyNodes nodes = structuredNodes(structure, lai);
            const StructuredLayout layout = structuredLayout(structure, nodes, lai, sza, saa, sunlit);
            const double weights[4] = {layout.soilSunlit, layout.soilTotal - layout.soilSunlit, layout.laiSunlit,
                                       layout.leafTotal - layout.laiSunlit};
            for (int k = 0; k < 4; ++k) check(name + " flux weights", weights[k], v[18 + k], where);
            const auto& rho = spectra["leafrho"];
            const auto& tau = spectra["leaftau"];
            const auto& soil = spectra["soilrho"];
            if (rho.size() == solarBins.size() && tau.size() == rho.size() && soil.size() == rho.size()) {
                const auto parts = structuredShortwaveComponents(solarBins, rho, tau, soil, structure, nodes, lai, rin,
                                                                 diffuse, sza, saa, sunlit);
                const double values[13] = {parts.soilDirect, parts.leafDirect, parts.soilDiffuseSun, parts.soilDiffuseShade,
                                           parts.leafDiffuseSun, parts.leafDiffuseShade, parts.soilMean, parts.leafMean,
                                           parts.parLeafDirect, parts.parLeafDiffuse, parts.parLeafDiffuseSun,
                                           parts.parLeafDiffuseShade,
                                           parts.incident > 0.0 ? 1.0 - parts.absorbed / parts.incident : 0.0};
                for (int k = 0; k < 12; ++k) checkRelative(name + " shortwave absorption", values[k], v[22 + k], where);
                check(name + " shortwave albedo", values[12], v[34], where);
            } else {
                check("eb spectra present", 0.0, 1.0, where);
            }
            const auto longwave = structuredLongwave(nodes, layout, leafE, soilE, sky, v[14], v[15], v[16], v[17], 5.67e-8);
            for (int k = 0; k < 4; ++k) checkRelative(name + " longwave absorption", longwave[k], v[35 + k], where);
            ++cases;
        } else if (tag == "case" && v.size() == 33) {
            const int kind = static_cast<int>(v[0]);
            const double lai = v[1], hotspot = v[2], s[3] = {v[3], v[4], v[5]}, base = v[6], azimuth = v[7];
            const double vza = v[8], vaa = v[9], sza = v[10], saa = v[11];
            const double leafE = v[12], soilE = v[13], rho = v[14], tau = v[15], soil = v[16], diffuse = v[17];
            const bool sunlit = v[18] != 0.0;
            const double* f = &v[19];
            const double* w = &v[23];
            const double brf = v[27];
            const double* sc = &v[28];
            const double multiple = v[32];
            const std::string name = kindNames[kind];
            const std::string where = "line " + std::to_string(cases + 1) + " lai " + std::to_string(lai) + " vza " +
                                      std::to_string(vza) + " vaa " + std::to_string(vaa) + " sza " + std::to_string(sza);
            const CanopyStructure structure = makeStructure(kind, s, base, azimuth);
            const double direct = sunlit ? 1.0 - diffuse : 0.0;
            // The general closure handles the homogeneous canopy as the degenerate row (0.5, 0, 1), as TiRT does.
            const FourFractions general = structuredFractions(structure, lai, hotspot, vza, vaa, sza, saa);
            const double generalParts[4] = {general.soilSun, general.soilShade, general.leafSun, general.leafShade};
            for (int k = 0; k < 4; ++k) check(name + " fractions (structured_canopy)", generalParts[k], f[k], where);
            if (kind == 0) {
                // Existing engine path: canopy.cpp fractions + hom3 node radiosity.
                const double relative = std::abs(std::fmod(vaa - saa + 540.0, 360.0) - 180.0);
                const FourFractions parts = canopyFractions(lai, hotspot, sza, vza, relative);
                const double engineParts[4] = {parts.soilSun, parts.soilShade, parts.leafSun, parts.leafShade};
                const HomCanopy nodes(lai);
                const ThermalScatter scatter = homThermalScatter<double>(nodes, leafE, soilE, vza, sza);
                const double engineScatter[4] = {scatter.soilSun, scatter.soilShade, scatter.leafSun, scatter.leafShade};
                const double emissivity[4] = {soilE, soilE, leafE, leafE};
                for (int k = 0; k < 4; ++k) {
                    check("hom fractions (canopy.cpp)", engineParts[k], f[k], where);
                    check("hom thermal scatter (hom3)", engineScatter[k], sc[k], where);
                    check("hom thermal weights", engineParts[k] * emissivity[k] + engineScatter[k], w[k], where);
                }
                check("hom reflectance", canopyReflectance(lai, hotspot, sza, saa, vza, vaa, rho, tau, soil, diffuse, sunlit), brf, where);
            } else {
                const CanopyNodes nodes = structuredNodes(structure, lai);
                const auto scatter = structuredThermalScatter(structure, nodes, lai, leafE, soilE, vza, vaa, sza, saa);
                const auto weights = structuredThermalWeights(structure, nodes, lai, hotspot, leafE, soilE, soilE, vza, vaa, sza, saa);
                for (int k = 0; k < 4; ++k) {
                    check(name + " thermal scatter", scatter[k], sc[k], where);
                    check(name + " thermal weights", weights[k], w[k], where);
                }
                check(name + " shortwave multiple",
                      structuredShortwaveMultiple(structure, nodes, lai, rho, tau, soil, vza, vaa, sza, saa, direct, diffuse),
                      multiple, where);
                check(name + " reflectance",
                      structuredReflectance(structure, nodes, lai, hotspot, rho, tau, soil, vza, vaa, sza, saa, diffuse, sunlit),
                      brf, where);
                if (kind == 1) rowCases.push_back({lai, hotspot, s[0], s[1], s[2], azimuth, vza, vaa, sza, saa, leafE, soilE});
            }
            ++cases;
        } else if (tag == "gap" && v.size() == 8) {
            const int kind = static_cast<int>(v[0]);
            const std::string where = "gap lai " + std::to_string(v[1]) + " zenith " + std::to_string(v[5]) + " relative " + std::to_string(v[6]);
            // TiRT's _gap is called with clamped zenith angles by its callers; the reference stores it as given.
            if (kind == 1) check("row gap", rowGap(v[1], v[2], v[3], v[4], v[5], v[6]), v[7], where);
            else check("crown gap", crownGap(v[1], v[2], v[3], v[4], v[5]), v[7], where);
        } else if (tag == "hemi" && v.size() == 6) {
            double covered, opened;
            rowSoilGaps(v[0], v[1], v[2], v[3], covered, opened);
            const std::string where = "hemi lai " + std::to_string(v[0]) + " width " + std::to_string(v[1]);
            check("row hemispherical gap (covered soil)", covered, v[4], where);
            check("row hemispherical gap (open soil)", opened, v[5], where);
        } else {
            // 未知标签或列数不符：以前静默跳过，现在记为失败（防空跑）。
            formatFailure("unknown tag or wrong column count",
                          file + ":" + std::to_string(lineNumber) + " tag '" + tag + "', " + std::to_string(v.size()) + " values");
            continue;
        }
        ++fileRows;
    }
    if (!fileRows) formatFailure("no checked rows in a reference file", file);
    }
    if (!cases) {
        std::fprintf(stderr, "no cases in the reference files\n");
        return 1000;
    }

    // Lookup table against the exact nodes (rows only): thermal weights of the row cases with both node builds.
    // The LAI is shifted off the table grid (step 0.05), where the linear interpolation error is largest.
    {
        std::map<std::array<double, 3>, RowHemisphere> tables;
        const auto start = std::chrono::steady_clock::now();
        double exactSeconds = 0.0, tableSeconds = 0.0;
        for (const auto& c : rowCases) {
            const double s[3] = {c[2], c[3], c[4]};
            const double lai = c[0] + 0.0237;
            const CanopyStructure structure = makeStructure(1, s, -1.0, c[5]);
            auto& table = tables[{c[2], c[3], c[4]}];
            if (!table.ready()) table.build(structure);
            const auto t0 = std::chrono::steady_clock::now();
            const CanopyNodes exact = structuredNodes(structure, lai);
            const auto t1 = std::chrono::steady_clock::now();
            const CanopyNodes fast = structuredNodes(structure, lai, &table);
            const auto a = structuredThermalWeights(structure, exact, lai, c[1], c[10], c[11], c[11], c[6], c[7], c[8], c[9]);
            const auto b = structuredThermalWeights(structure, fast, lai, c[1], c[10], c[11], c[11], c[6], c[7], c[8], c[9]);
            const auto t2 = std::chrono::steady_clock::now();
            exactSeconds += std::chrono::duration<double>(t1 - t0).count();
            tableSeconds += std::chrono::duration<double>(t2 - t1).count();
            for (int k = 0; k < 4; ++k) check("row thermal weights, lookup table vs exact nodes", b[k], a[k], "lai " + std::to_string(lai), 1e-5);
            const double brfExact = structuredReflectance(structure, exact, lai, c[1], 0.45, 0.45, 0.2, c[6], c[7], c[8], c[9], 0.2, true);
            const double brfFast = structuredReflectance(structure, fast, lai, c[1], 0.45, 0.45, 0.2, c[6], c[7], c[8], c[9], 0.2, true);
            check("row NIR reflectance, lookup table vs exact nodes", brfFast, brfExact, "lai " + std::to_string(lai), 1e-4);
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!rowCases.empty())
            std::printf("timing: exact row nodes %.1f us each; table nodes + 2 weight evaluations %.1f us each; %zu tables, %.2f s in total\n",
                        1e6 * exactSeconds / rowCases.size(), 1e6 * tableSeconds / rowCases.size(), tables.size(), total);
    }

    long long failures = 0, deviations = 0;
    std::printf("%-52s %10s %9s %12s  %s\n", "quantity", "checks", "failures", "max |diff|", "worst case");
    for (const auto& [name, tally] : tallies) {
        if (tally.informational) {
            // 只报告：失败列写超出容差的个数（不计入退出码）。
            std::printf("%-52s %10lld %9s %12.3e  %s  [report only: %lld above tolerance]\n", name.c_str(), tally.checks, "-",
                        tally.worst, tally.where.c_str(), tally.failures);
            deviations += tally.failures;
            continue;
        }
        std::printf("%-52s %10lld %9lld %12.3e  %s\n", name.c_str(), tally.checks, tally.failures, tally.worst, tally.where.c_str());
        failures += tally.failures;
    }
    std::printf("%lld cases, tolerance %.1e, %lld failed checks (%lld report-only differences: %s)\n", cases, tolerance, failures,
                deviations, kIntentionalDeviation);
    return static_cast<int>(std::min<long long>(failures, 999));
}
