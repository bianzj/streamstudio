// 共享叶光学的原生参照，供阔叶和针叶模型逐波长对照。
#include "leaf_optics.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// 按模型读取参数，每行输出同一采样波长的反射率和透射率。
int main(int argc, char** argv)
{
    if (argc != 3)
        return 1;
    std::cout << std::setprecision(17);
    const std::string model = argv[1];
    if (model == "liberty" || model == "liberty-1nm") {
        liberty::Parameters needle;
        for (const auto& field : liberty::fields)
            if (!(std::cin >> (needle.*field.member)))
                return 2;
        if (model == "liberty") {
            for (const auto& sample : liberty::spectrum(needle))
                std::cout << sample.reflectance << ' ' << sample.transmittance << '\n';
        } else {
            const auto result = leafoptics::needleSpectrum(needle);
            for (std::size_t i = 0; i < result.reflectance.size(); ++i)
                std::cout << result.reflectance[i] << ' ' << result.transmittance[i] << '\n';
        }
        return 0;
    }
    if (model != "prospect")
        return 3;

    std::ifstream table(argv[2]);
    std::string line;
    std::getline(table, line);
    std::vector<float> nr, kab, kw, kdm, ks;
    while (std::getline(table, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        float wavelength, index, chlorophyll, carotenoid, brown, water, dryMatter;
        if (!(std::istringstream(line) >> wavelength >> index >> chlorophyll >> carotenoid >> brown >> water >> dryMatter))
            return 4;
        nr.push_back(index);
        kab.push_back(chlorophyll);
        kw.push_back(water);
        kdm.push_back(dryMatter);
        ks.push_back(brown);
    }
    leafoptics::ProspectParameters leaf;
    if (!(std::cin >> leaf.n >> leaf.cab >> leaf.cw >> leaf.cdm >> leaf.cs))
        return 5;
    const auto result = leafoptics::prospect({nr, kab, kw, kdm, ks}, leaf);
    for (std::size_t i = 0; i < result.reflectance.size(); ++i)
        std::cout << result.reflectance[i] << ' ' << result.transmittance[i] << '\n';
    return 0;
}
