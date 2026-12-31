// 像元数值边界审计：对输入时间、空间掩膜、受限优化及各波段物理量分别计错。
#include "pixeleb/forcing/forcing_resample.h"
#include "pixeleb/shortwave.h"
#include "shared/imaging/map_step.h"
#include "shared/imaging/physics/constants.h"
#include "shared/imaging/physics/hapke.h"
#include "shared/imaging/physics/microwave.h"
#include "shared/imaging/physics/microwave_atmosphere.h"
#include "shared/imaging/physics/microwave_presets.h"
#include "shared/imaging/physics/radar.h"
#include "shared/io/raster.h"
#include "shared/io/utc.h"

#include <cmath>
#include <iostream>
#include <vector>

// 各组检查共享失败计数，不依赖实际工程输出。
namespace {

int failures = 0;

// 累加失败但不中断后续检查，便于一次定位多项异常。
void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

// 检查分段辐射记录能否完整覆盖目标小时，缺一段时不得视为有效。
void checkRadiationCoverage()
{
    using namespace stream;
    using Kind = RecordsCoverResult::Kind;
    ForcingChannel channel;
    channel.kind = "interval_mean";
    channel.stamp = "interval_end";
    constexpr int64_t hour = 477003;
    const std::vector<double> times{hour - 0.75, hour - 0.5, hour - 0.25, hour};
    require(checkRecordsCover(channel, 0.25, times, true, 6.0, hour, hour).kind == Kind::Covered,
            "Four contiguous 15-minute records must cover the hour");
    require(checkRecordsCover(channel, 0.25, {times[0], times[2], times[3]}, true, 6.0, hour, hour).kind == Kind::FluxHourUncovered,
            "A missing 15-minute record must leave the hour uncovered");
    std::vector<double> hourly;
    distributeFlux(fluxRecordsFrom(channel, 0.25, times, {200, 250, 300, 350}), FluxShape::Smooth, 0, 0, hour, hour, hourly);
    require(std::abs(hourly[0] - 275) < 1e-9, "Subhourly energy must be conserved in the hourly average");
    channel.kind = "cumulative";
    channel.resetHourUtc = 0;
    require(checkRecordsCover(channel, 0.25, times, true, 6.0, hour, hour).kind == Kind::FluxHourUncovered,
            "A cumulative record needs its preceding record unless it starts at the reset time");
    channel.kind = "instant";
    require(checkRecordsCover(channel, 1, {hour, hour + 1}, false, 6, hour, hour + 1, kInstantRadiationShiftHours).kind == Kind::NoRecordBefore,
            "Instantaneous irradiance at the first hour needs an earlier record to reconstruct the preceding midpoint");
    require(checkRecordsCover(channel, 1, {hour - .5, hour + .5}, false, 6, hour, hour + 1, kInstantRadiationShiftHours).kind == Kind::Covered,
            "Instantaneous samples exactly at the radiation hour midpoints must cover both hours");
}

// 验证显式时区优先级、无时分秒的日期及非法时间输入。
void checkForcingTimestamps()
{
    using namespace stream;
    const double expected = secondsFromUtc({2024, 6, 1, 4});
    double seconds = 0;
    require(parseForcingTimestamp("2024-06-01T12:00:00+0800", -6, false, seconds) && seconds == expected,
            "An explicit compact station offset must override the configured offset");
    require(parseForcingTimestamp("2024-06-01 12:00:00 +08:00", 0, true, seconds) && seconds == expected,
            "CF origins must use the explicitly supplied offset");
    require(parseForcingTimestamp("2024-6-1", 0, true, seconds) && seconds == secondsFromUtc({2024, 6, 1}),
            "CF origins can be dates without an explicit clock");
    require(!parseForcingTimestamp("2024-02-30T00:00:00Z", 0, false, seconds) &&
                !parseForcingTimestamp("2024-06-01T12:00:00+08:99", 0, false, seconds) &&
                !parseForcingTimestamp("2024-06-01T12:00:00+0800junk", 0, false, seconds),
            "Invalid dates, offsets and trailing characters must be rejected");
}

// 耦合变量触界后仍需优化自由分量，同时允许已触界变量回到区间内。
void checkBoundedMap()
{
    using namespace stream::map_detail;
    const Matrix normal{{{2, 1}, {1, 2}}};
    const Controls zero{}, sd{1, 2}, low{-100, -100}, high{1, 100};
    Controls next{};
    require(boundedMapStep(normal, {6, 6}, zero, sd, low, high, 2, next) &&
                std::abs(next[0] - 1) < 1e-12 && std::abs(next[1] - 2.5) < 1e-12,
            "A bound on one coupled control must leave the other coordinate at its constrained optimum");
    const Controls active{1, 2.5};
    require(boundedMapStep(normal, {-2, -1}, active, sd, low, high, 2, next) &&
                std::abs(next[0]) < 1e-12 && std::abs(next[1] - 2.5) < 1e-12,
            "A control already at its upper bound must be able to move inward");
}

// 用内存栅格组合显式掩膜和缺测哨兵，检查读取后的有效像元。
void checkRasterMask()
{
    GDALAllRegister();
    auto* driver = GetGDALDriverManager()->GetDriverByName("MEM");
    GDALDatasetUniquePtr dataset(driver->Create("", 4, 1, 1, GDT_Float32, nullptr));
    auto* band = dataset->GetRasterBand(1);
    float temperatures[] = {298, 335, -9999, 305};
    unsigned char validity[] = {255, 0, 255, 64};
    if (band->RasterIO(GF_Write, 0, 0, 4, 1, temperatures, 4, 1, GDT_Float32, 0, 0) != CE_None ||
        band->CreateMaskBand(GMF_PER_DATASET) != CE_None ||
        band->GetMaskBand()->RasterIO(GF_Write, 0, 0, 4, 1, validity, 4, 1, GDT_Byte, 0, 0) != CE_None) {
        require(false, "Could not create GDAL test fixture");
        return;
    }
    band->SetNoDataValue(-9999);
    band->SetScale(0.5);
    band->SetOffset(10);
    stream::Grid grid;
    grid.width = 4;
    grid.height = 1;
    const auto result = stream::readBand(*dataset, 1, grid, "validity mask");
    require(result[0] == 159 && std::isnan(result[1]) && std::isnan(result[2]) && result[3] == 162.5,
            "Both explicit mask and numeric NoData must be applied before scale and offset");
}

// 以均匀光谱核对不同分箱宽度在光合有效辐射边界处的积分。
void checkParBoundary()
{
    using namespace stream;
    std::vector<float> direct(kSpectralCount, 1.0f), diffuse(kSpectralCount, 2.0f);
    // 保持直射、漫射谱不变，只改变分箱宽度。
    const auto integrate = [&](int width) {
        auto bins = makeSolarBins(direct, diffuse, width);
        double photons = 0;
        for (size_t i = 0; i < bins.size(); ++i) photons += (bins.direct[i] + bins.diffuse[i]) * bins.photon[i];
        return photons;
    };
    const double reference = integrate(1);
    for (const int width : {10, 50, 76, 100})
        require(std::abs(integrate(width) / reference - 1.0) < 1e-12,
                "Binning must retain photon weight at and below 700 nm");
}

// 2026-12-10：Hapke 土壤方向发射率 CPU/GPU 统一——闭式半球均值 + 同一锚定（半球平均 = 地类发射率）。
// 检查：闭式半球均值等于目标；与 180 段中点积分一致（<2e-5）；天底方向发射率高于半球值且随天顶角单调下降。
void checkHapkeAnchoring()
{
    using namespace stream;
    for (const double K : {0.5, 1.0, 1.5, 3.0}) {
        for (const double target : {0.80, 0.90, 0.955, 0.97, 0.99}) {
            const double w = hapkeAlbedoForHemispherical(K, target);
            require(std::abs(hapkeHemisphericalEmissivity(K, w) - target) < 1e-9,
                    "The closed-form hemispherical mean must equal the class emissivity");
            double midpoint = 0.0;
            constexpr int kBands = 180;
            for (int band = 0; band < kBands; ++band) {
                const double mu = (band + 0.5) / kBands;
                const double zenith = std::acos(std::min(mu, 1.0)) * 180.0 / kPi;
                midpoint += 2.0 * mu * hapkeEmissivity(zenith, K, w) / kBands;
            }
            require(std::abs(midpoint - target) < 2e-5,
                    "The closed-form hemispherical mean must match the 180-band midpoint rule");
            const double nadir = hapkeEmissivity(0.0, K, w);
            const double grazing = hapkeEmissivity(89.0, K, w);
            require(nadir > target - 1e-9 && grazing < nadir,
                    "Directional emissivity must peak at nadir and fall towards grazing view");
        }
    }
    const double w = hapkeAlbedoForHemispherical(1.0, 0.955);
    const double nadir = hapkeEmissivity(0.0, 1.0, w);
    require(std::abs(nadir - 0.9662) < 5e-4,
            "Hapke K=1 with a 0.955 hemispherical emissivity must give a 0.9662 nadir emissivity");
}

// 用固定参考行检查被动微波正向响应。
void checkMicrowaveForward()
{
    using namespace stream;
    // 同一行保存输入条件及对应的微波参考量。
    struct Ref {
        double sm, ts, tc, lai, inc, freq, tbH, tbV, eH, eV;
    };
    const Ref refs[] = {
        {0.20, 307.5, 302.5, 2.0, 40.0, 1.41,  239.480611812038, 272.098399345275, 0.725709089581, 0.862183151737},
        {0.35, 295.0, 290.0, 4.5, 55.0, 6.925, 230.953417345280, 252.447696136442, 0.584425223213, 0.739182786563},
        {0.10, 315.0, 305.0, 0.0, 30.0, 10.65, 282.071089799603, 288.306972647480, 0.895463777142, 0.915260230627},
        {0.45, 285.0, 283.0, 6.0,  0.0, 1.41,  229.138135646115, 229.138135646115, 0.676036871868, 0.676036871868},
    };
    for (const auto& c : refs) {
        const auto r = microwaveForward(c.sm, c.ts, c.tc, c.lai, c.inc, c.freq);
        require(r.ok && !r.qInterpolated, "Standard L/C/X microwave forward must succeed without Q interpolation");
        require(std::abs(r.tbH - c.tbH) < 1e-10 && std::abs(r.tbV - c.tbV) < 1e-10 &&
                    std::abs(r.emissivityH - c.eH) < 1e-11 && std::abs(r.emissivityV - c.eV) < 1e-11,
                "Passive microwave forward must match stream_core/microwave.py reference vectors");
    }
    const auto pct = microwaveForward(20.0, 307.5, 302.5, 2.0, 40.0, 1.41);
    require(!pct.ok, "Microwave kernel must reject percentage inputs; use volumetric fraction 0.20");
    const auto oob = microwaveForward(0.20, 300.0, 300.0, 1.0, 75.0, 1.41);
    require(!oob.ok, "Microwave incidence > 70 deg must return ok=false");
    const auto ku = microwaveForward(0.25, 300.0, 298.0, 1.5, 50.0, 18.7);
    require(ku.ok && ku.qInterpolated && ku.tbV > ku.tbH, "Out-of-anchor Ku-band frequency must use interpolated/clamped Q");
    const auto water = microwaveWaterForward(290.0, 40.0, 1.41);
    require(water.ok && water.emissivityH > 0.2 && water.emissivityH < water.emissivityV && water.emissivityV < 0.7,
            "Open water microwave Debye/Fresnel emissivity must be physical with eV > eH");
    // 三维极化旋转与表面介电核检验
    const double th = 40.0 * kPi / 180.0;
    const std::array<double, 3> viewY{0.0, std::cos(th), std::sin(th)};
    const auto rotFlat = microwaveRotatePolarization(220.0, 260.0, viewY, {0.0, 1.0, 0.0});
    require(std::abs(rotFlat[0] - 220.0) < 1e-12 && std::abs(rotFlat[1] - 260.0) < 1e-12,
            "Flat ground polarization rotation must be identity");
    const auto rotWall = microwaveRotatePolarization(220.0, 260.0, viewY, {1.0, 0.0, 0.0});
    require(std::abs(rotWall[0] - 260.0) < 1e-12 && std::abs(rotWall[1] - 220.0) < 1e-12,
            "Side-viewed vertical wall must swap local h/v into global H/V");
    const double s3 = 1.0 / std::sqrt(3.0);
    const auto rotSlope = microwaveRotatePolarization(210.0, 275.0, viewY, {s3, s3, s3});
    require(std::abs((rotSlope[0] + rotSlope[1]) - (210.0 + 275.0)) < 1e-12,
            "3D polarization rotation must conserve total brightness intensity");
    const auto metal = microwaveDielectricSurface({1.0, 1.0e6}, 40.0, 1.41, 0.0);
    const auto concrete = microwaveDielectricSurface({5.5, 0.5}, 40.0, 1.41, 2.0, 50.0);
    require(metal.ok && metal.eh < 0.02 && metal.ev < 0.02, "Metal surface must have near-zero microwave emissivity");
    require(concrete.ok && concrete.eh > 0.6 && concrete.ev > concrete.eh && concrete.ev < 1.0,
            "Concrete surface must yield physical H < V emissivity");
}

// 主动微波 SAR：与 streamjax.obs.radar 逐项一致（参考向量由 JAX x64 生成），并检验极化旋转、二面角与预设表。
void checkRadarForward()
{
    using namespace stream;
    // 土壤水分、叶面积、入射角和频率对应三种极化的参考值。
    struct Ref { double sm, lai, inc, freq, vv, vh, hh; };
    const Ref refs[] = {
        {0.20, 2.0, 35.0, 5.405, 2.145966213166442e-01, 2.434077448796794e-02, 1.965442587938718e-01},
        {0.35, 0.0, 40.0, 1.26,  5.773274366013902e-02, 2.830608728911773e-03, 2.977771093452553e-02},
        {0.10, 4.0, 30.0, 9.65,  2.150871282266927e-01, 2.928047908265576e-02, 2.137842077360288e-01},
        {0.30, 1.0, 45.0, 0.435, 3.863990012082635e-02, 6.347065319904509e-03, 3.237680090934967e-02},
    };
    // 按结果量级缩放容差，避免小量的相对误差放大。
    const auto close = [](double a, double b) { return std::abs(a - b) <= 1e-10 * std::max(1.0, std::abs(b)); };
    for (const auto& c : refs) {
        const auto r = radarLandForward(c.sm, c.lai, c.inc, c.freq);
        require(r.ok && close(r.vv, c.vv) && close(r.vh, c.vh) && close(r.hh, c.hh),
                "Active microwave land forward (Oh 2004 + WCM) must match streamjax.obs.radar reference vectors");
        require(r.vv > r.vh && r.hh > r.vh, "Co-polarized backscatter must exceed cross-pol");
    }
    const auto urban = radarUrbanForward(1.0, 35.0, 5.405);
    require(urban.ok && close(urban.vv, 2.061965763683877e-01) && close(urban.vh, 4.228968482616578e-02) &&
                close(urban.hh, 3.085311380782440e-01) && urban.hh > urban.vv,
            "Urban radar forward must match JAX and show HH > VV dihedral uplift");
    const auto water = radarWaterSurface(5.405, 290.0, 35.0, 6.0);
    require(water.ok && close(water.vv, 1.024633762452343e-02) && close(water.vh, 1.333326099328686e-04) &&
                close(water.hh, 3.127311998542012e-03) && water.vv > water.hh,
            "Open-water Bragg backscatter must match JAX with VV > HH");
    const auto dry = radarLandForward(0.05, 0.0, 35.0, 5.405), wet = radarLandForward(0.40, 0.0, 35.0, 5.405);
    require(dry.ok && wet.ok && wet.vv > dry.vv, "Wetter soil must give higher VV backscatter");
    require(!radarLandForward(0.2, 1.0, 80.0, 5.405).ok, "Radar incidence > 75 deg must return ok=false");
    const auto soilOnly = radarSoilSurface(5.405, 0.25, 35.0);
    const auto bare = radarLandForward(0.25, 0.0, 35.0, 5.405);
    require(close(soilOnly.vv, bare.vv) && close(soilOnly.hh, bare.hh), "WCM with LAI = 0 must reduce to bare soil");

    const double th = 35.0 * kPi / 180.0;
    const std::array<double, 3> viewY{0.0, std::cos(th), std::sin(th)};
    const auto flat = radarRotateBackscatter(0.2, 0.02, 0.15, viewY, {0.0, 1.0, 0.0});
    require(close(flat[0], 0.2) && close(flat[1], 0.02) && close(flat[2], 0.15), "Flat-ground radar rotation must be identity");
    const auto wall = radarRotateBackscatter(0.2, 0.02, 0.15, viewY, {1.0, 0.0, 0.0});
    require(close(wall[0], 0.15) && close(wall[2], 0.2) && close(wall[1], 0.02), "Side wall must swap HH and VV");
    const double s3 = 1.0 / std::sqrt(3.0);
    const auto slope = radarRotateBackscatter(0.2, 0.02, 0.15, viewY, {s3, s3, s3});
    require(std::abs((slope[0] + slope[2] + 2.0 * slope[1]) - (0.2 + 0.15 + 0.04)) < 1e-12,
            "Radar polarization rotation must conserve span HH + VV + 2 VH");

    require(findMicrowavePreset(radarPresets(), "Sentinel-1") != nullptr &&
                findMicrowavePreset(passiveMicrowavePresets(), "AMSR2")->channels.size() == 7 &&
                findMicrowavePreset(radarPresets(), "unknown-sar") == nullptr,
            "Microwave sensor presets must resolve case/separator-insensitive keys");
    for (const auto& p : passiveMicrowavePresets())
        for (const auto& ch : p.channels)
            require(ch.frequencyGHz >= kMicrowaveFreqMinGHz && ch.frequencyGHz <= kMicrowaveFreqMaxGHz, "Passive preset channel out of range");
    for (const auto& p : radarPresets())
        for (const auto& ch : p.channels)
            require(ch.frequencyGHz >= kRadarFreqMinGHz && ch.frequencyGHz <= kRadarFreqMaxGHz, "Radar preset channel out of range");
}

// 海面（盐水介电 + 风浪几何光学 + 白冠）与微波大气（O2/H2O/云液水，上行/下行/透过率）。
void checkSeaAndAtmosphere()
{
    using namespace stream;
    // 按调用方指定的相对阈值比较海面和大气参考量。
    const auto close = [](double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(1.0, std::abs(b)); };
    // 盐度 0 精确退化为纯水；35 psu 与 streamjax.obs.radar.water_dielectric 逐项一致。
    const auto fresh = waterDielectric(1.41, 293.15, 0.0), sea = waterDielectric(1.41, 293.15, 35.0);
    require(close(fresh.real(), 79.5842299686, 1e-10) && close(fresh.imag(), 6.1377092456, 1e-9),
            "Fresh water dielectric must stay identical to the pure-water Debye model");
    require(close(sea.real(), 72.0054183625, 1e-10) && close(sea.imag(), 66.4484116833, 1e-10),
            "Sea water (35 psu) dielectric must match streamjax water_dielectric");
    const auto seaRadar = radarWaterSurface(5.405, 290.0, 35.0, 6.0, false, 35.0);
    require(seaRadar.ok && close(seaRadar.vv, 1.029404144200564e-02, 1e-10) && close(seaRadar.hh, 3.137928475663314e-03, 1e-10),
            "Sea radar backscatter must match streamjax radar_water_forward(salinity=35)");
    // Ku 波段天底海面 σ⁰（6 m/s）应落在高度计常见的 10–14 dB。
    const auto nadirKu = radarWaterSurface(13.575, 293.0, 0.0, 6.0, false, 35.0);
    require(nadirKu.ok && nadirKu.vvDb > 10.0 && nadirKu.vvDb < 14.0, "Ku-band nadir sea backscatter must be altimeter-like");
    // 风浪：U = 0 精确等于光滑 Fresnel；风速增大时 H 极化发射率上升；白冠覆盖率单调。
    const auto calm = microwaveSeaSurface(10.65, 293.15, 53.0, 0.0, 35.0);
    const auto flat = microwaveDielectricSurface(waterDielectric(10.65, 293.15, 35.0), 53.0, 10.65, 0.0);
    require(calm.ok && close(calm.eh, flat.eh, 1e-14) && close(calm.ev, flat.ev, 1e-14), "Calm sea must reduce to flat Fresnel");
    const auto windy = microwaveSeaSurface(37.0, 293.15, 53.0, 15.0, 35.0);
    const auto calm37 = microwaveSeaSurface(37.0, 293.15, 53.0, 0.0, 35.0);
    require(windy.ok && windy.eh > calm37.eh + 0.02 && windy.ev < 1.0 && windy.ev > windy.eh,
            "Wind-roughened sea must raise H-pol emissivity and keep eV > eH at 53 deg");
    const auto nadir = microwaveSeaSurface(10.65, 293.15, 0.0, 10.0, 35.0);
    require(nadir.ok && std::abs(nadir.eh - nadir.ev) < 1e-9, "Isotropic rough sea at nadir must be unpolarized");
    require(seaFoamFraction(0.0) == 0.0 && seaFoamFraction(7.0) < seaFoamFraction(15.0) && seaFoamFraction(100.0) <= 1.0,
            "Foam coverage must be monotonic and bounded");

    // 大气：L 波段天顶光学厚度约 0.008 Np（≈0.035 dB），天底下行天空亮温约 4.8 K（含 2.725 K 宇宙背景）；
    // 22.235 GHz 水汽线吸收明显强于 36.5 GHz；云液水增加 Ka 波段光学厚度；传感器在地面时 Γ = 1、T_up = 0。
    MicrowaveAtmosphereConfig cfg;
    cfg.enabled = true;
    const MicrowaveAtmosphereBand l(cfg, 1.41), k(cfg, 22.235), ka(cfg, 36.5);
    const auto lz = l.evaluate(0.0);
    require(l.zenithOpticalDepth() > 0.006 && l.zenithOpticalDepth() < 0.011 && lz.downwellingK > 4.0 && lz.downwellingK < 6.0,
            "L-band clear-sky opacity and sky brightness must be physical");
    require(k.zenithOpticalDepth() > ka.zenithOpticalDepth() && k.zenithOpticalDepth() > 0.08 && k.zenithOpticalDepth() < 0.25,
            "22.235 GHz water-vapour line must exceed the 36.5 GHz window");
    const auto ka53 = ka.evaluate(53.0);
    require(close(ka53.transmittance, std::exp(-ka.zenithOpticalDepth() / std::cos(53.0 * kPi / 180.0)), 1e-12) &&
                close(ka.at(53.0).transmittance, ka53.transmittance, 1e-9),
            "Slant transmittance must equal exp(-tau/mu) and the LUT must match exact evaluation on grid nodes");
    require(ka53.upwellingK > ka.evaluate(0.0).upwellingK && ka53.downwellingK > ka53.upwellingK,
            "Atmospheric emission must increase with path length; downwelling includes the cosmic background");
    cfg.cloudLiquidWater = 0.3;
    require(MicrowaveAtmosphereBand(cfg, 36.5).zenithOpticalDepth() > ka.zenithOpticalDepth() + 0.03,
            "Cloud liquid water must add Ka-band opacity");
    cfg.cloudLiquidWater = 0.0;
    cfg.sensorAltitudeM = 0.0;
    const auto ground = MicrowaveAtmosphereBand(cfg, 36.5).evaluate(30.0);
    require(close(ground.transmittance, 1.0, 1e-15) && ground.upwellingK == 0.0 && ground.downwellingK > 10.0,
            "A ground-level sensor sees no atmospheric path but the surface still reflects the sky");
    const MicrowaveAtmosphereSample s{0.9, 20.0, 30.0};
    require(close(microwaveToaBrightness(200.0, 0.6, 0.8, s), 20.0 + 0.9 * (200.0 + 0.64 * 0.4 * 30.0), 1e-14),
            "TOA brightness must equal T_up + Gamma (T_toc + gamma^2 (1 - e) T_dn)");
}

}  // namespace

// 依次运行独立审计项，并汇总失败状态。
int main()
{
    checkRadiationCoverage();
    checkForcingTimestamps();
    checkRasterMask();
    checkParBoundary();
    checkBoundedMap();
    checkHapkeAnchoring();
    checkMicrowaveForward();
    checkRadarForward();
    checkSeaAndAtmosphere();
    return failures ? 1 : 0;
}
