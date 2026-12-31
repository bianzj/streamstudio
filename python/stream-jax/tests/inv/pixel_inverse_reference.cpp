// 像元反演参照：通过原生成像链路生成供 JAX 检查的单像元产品。
#include "inversion.h"
#include "assimilation.h"

#include <iomanip>
#include <iostream>

// One real GDAL pixel, using the same preparation, solver, and product writers as imaging.
int main(int argc, char** argv) {
    using namespace stream;
    if (argc != 8) return 2;
    GDALAllRegister();
    ImageConfig config;
    config.outputDir = argv[1];
    const std::string mode = argv[2];
    const double area = std::stod(argv[3]);
    Grid grid;
    grid.width = grid.height = 1;
    const std::vector<float> code{1}, lai{static_cast<float>(area)}, zero{0}, lat{40}, lon{0}, moisture{.25f}, sky{335};
    ClassTable classes;
    auto& vegetation = classes.classes[1];
    vegetation.surface = SurfaceKind::Vegetation;
    vegetation.groundKind = GroundKind::Flat;
    vegetation.ground.emissivity = .9375f;
    vegetation.leaf.reflTir = .03125f;
    vegetation.leaf.transTir = 0;
    vegetation.canopy.hotspot = .1875f;
    const std::map<int, MoistureSoilEmissivity> tables;
    std::array<std::vector<float>, 4> background{{{314}, {296}, {305}, {299}}};
    const double overpass = 1718881200;
    const Sun sun = solarPosition(overpass, lat[0], lon[0], 0);
    std::cout << std::setprecision(17) << "SUN " << sun.zenith << ' ' << sun.azimuth << '\n';
    if (mode == "assim") {
        auto& as = config.assimilation;
        as.observation = AssimilationObservation::Components;
        as.data = (config.outputDir / "observations.tif").string();
        std::vector<std::vector<float>> data;
        for (int i = 0; i < 4; ++i) data.push_back({std::stof(argv[4+i])});
        writeTiff(as.data, grid, data, {"Tss", "Tsh", "Tcs", "Tch"});
        const TerrainFields terrain;
        const std::map<int, std::vector<double>> optics;
        const std::vector<std::vector<double>> soil;
        runAssimilation({config, classes, grid, code, lai, zero, zero, lat, lon, zero, moisture,
                         nullptr, nullptr, tables, terrain, optics, optics, soil, 0, 1, 0, 1,
                         overpass, false, {}, 0, 1, &sky}, background);
    } else {
        auto& inv = config.inversion;
        inv.target = mode == "lst" ? InversionTarget::Lst : InversionTarget::Lsct;
        inv.priorCorrelation = .35;
        const double wavelengths[] = {8.5, 10.5, 11.25, 12};
        const double angles[] = {3., 32., 54., 67.};
        for (int i = 0; i < 4; ++i) {
            InversionObservation sample;
            sample.kind = i % 2 ? ObservationKind::Lst : ObservationKind::Brightness;
            sample.value.value = std::stod(argv[4+i]);
            sample.sigma = .5 + .25*i;
            sample.wavelength = wavelengths[i];
            sample.vza.value = angles[i];
            sample.vaa.value = 40 + 60*i;
            inv.observations.push_back(sample);
        }
        runInversion({config, classes, grid, code, lai, zero, zero, lat, lon, zero, moisture,
                      tables, 0, 1, 0, 1, overpass, 0, 1, &sky}, background);
    }
    const std::string stem = mode == "assim" ? "analysis" : mode;
    for (const auto& name : {mode == "assim" ? "analysis_components" : mode, stem + "_uncertainty", stem + "_qa"}) {
        auto file = openRaster((config.outputDir / (name + ".tif")).string(), name);
        std::cout << std::defaultfloat << std::setprecision(17) << "BANDS";
        for (int i = 1; i <= file->GetRasterCount(); ++i)
            std::cout << ' ' << readBand(*file, i, grid, name)[0];
        std::cout << '\n';
    }
}
