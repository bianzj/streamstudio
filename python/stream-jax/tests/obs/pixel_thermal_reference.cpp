// 像元热观测参照：比较地形和材料共同作用下的亮温、地表温度及偏导。
#include "thermal_view.h"

#include <iomanip>
#include <iostream>
#include <string>

// 为四个分量温度、叶面积指数和土壤湿度分别播种，核验原值与求导路径的有效性一致。
int main()
{
    using namespace stream;
    std::cout << std::setprecision(17);
    std::string mode, wetField;
    bool reference;
    double sz, sa, vz, va, slope, aspect, coverage, end, roughness, dry, leaf, hotspot, sky;
    if (!(std::cin >> mode >> reference >> sz >> sa >> vz >> va >> slope >> aspect >> coverage >> end
                   >> roughness >> dry >> wetField >> leaf >> hotspot >> sky)) return 2;

    std::array<double, 4> temperatures;
    for (auto& temperature : temperatures) {
        std::string field;
        if (!(std::cin >> field)) return 2;
        temperature = std::stod(field);
    }
    double lai;
    std::string moistureField;
    size_t bands;
    if (!(std::cin >> lai >> moistureField >> bands)) return 2;
    const double moisture = std::stod(moistureField);
    std::vector<double> wavelengths(bands);
    for (auto& wavelength : wavelengths) {
        if (!(std::cin >> wavelength)) return 2;
        wavelength /= 1000.0;  // JAX inputs are nm. Native Planck expects µm.
    }

    const std::vector<float> slopes{static_cast<float>(slope)};
    const std::vector<float> aspects{static_cast<float>(aspect)};
    const std::vector<float> coverages{static_cast<float>(coverage)};
    TerrainFields fields;
    using Mode = TerrainRadiation;
    if (mode == "single" || mode == "facet") {
        fields.mode = mode == "single" ? Mode::Single : Mode::Facet;
        fields.slope = &slopes;
        fields.aspect = &aspects;
    } else if (mode == "hill") {
        fields.mode = Mode::Hill;
        fields.coneSlope = &slopes;
        fields.coneDensity = &coverages;
    } else if (mode == "ridge") {
        fields.mode = Mode::Ridge;
        fields.ridgeSlope = &slopes;
        fields.ridgeAspect = &aspects;
        fields.ridgeDensity = &coverages;
        fields.endFraction = end;
    } else if (mode != "flat") {
        return 3;
    }

    ThermalScene scene;
    if (!thermalSceneAt(fields, 0, sz, sa, vz, va, scene)) {
        std::cout << "0\n";
        return 0;
    }
    // Use the class-material rules applied by image.cpp and setThermalMaterial.
    dry = std::clamp(dry, 1e-6, 1.0);
    MoistureSoilEmissivity hapke;
    hapke.build(roughness, dry, soilSaturatedEmissivity(dry, std::stod(wetField)));
    scene.hapke = &hapke;
    scene.soilFixed = std::clamp(dry, 0.01, 1.0);
    scene.leafEmissivity = leaf;
    scene.hotspot = hotspot;
    scene.reference = reference;
    scene.skyTemperature = skyTemperatureFromLongwave(sky);

    std::vector<double> brightness, surface;
    const bool valid = thermalPixel(scene, temperatures, lai, moisture, wavelengths, brightness, surface);
    std::cout << valid << '\n';
    std::array<Ad, 4> seeded;
    for (int k = 0; k < 4; ++k) seeded[k] = Ad::seed(temperatures[k], k);
    std::vector<Ad> brightnessAd, surfaceAd;
    const bool adValid = thermalPixel(scene, seeded, Ad::seed(lai, 4), Ad::seed(moisture, 5), wavelengths,
                                      brightnessAd, surfaceAd);
    if (valid != adValid) return 4;
    if (!valid) return 0;
    // 波段内先写普通值和自动微分原值，再按播种顺序写六项偏导。
    const auto print = [bands](const auto& values, const auto& differentiated) {
        for (size_t band = 0; band < bands; ++band) {
            std::cout << values[band] << ' ' << differentiated[band].v;
            for (int k = 0; k < 6; ++k) std::cout << ' ' << differentiated[band].d[k];
            std::cout << '\n';
        }
    };
    print(brightness, brightnessAd);
    print(surface, surfaceAd);
}
