// ==========================================================================
// 文件：compo.cpp
// 功能：把工程 XML 中的光学/热学/冠层属性（材质光谱、热属性、冠层、叶/土/水参数）整理成各模式
//       meshio 里按名称索引的数组，并调用共享叶片光谱模型与土壤 BSM。
// 主要模块：
//   1. 匿名命名空间内部辅助：withLeafAngles（SAIL 叶倾角频率与 diffuseG）、bounded、
//      波长单位转换、光谱文本文件读取（readSpectrumFile）、按波长线性插值（interpolateValue）
//   2. createCompOptical（RayTracing / VoxelRT 两个重载）：材质光谱 + 热属性（+ VoxelRT 冠层）
//   3. resolveSpectrals：把 PROSPECT/LIBERTY/BSM/导入文件/面板数值统一重采样到目标波长，并做限幅与
//      热红外平坦值处理
//   4. createCompProperty（VoxelEB）：热属性、传感器波长与固定波长两套光谱、冠层与叶/土/水属性
//   5. bsm：土壤 BSM（Brightness-Shape-Moisture）干/湿反射率
// 数据流：FileIO 解析出的 *Xml 结构（spectralxmls、thermalxmls、canopyxmls、propxmls）
//       → resolveSpectrals 等 → 写入 meshio->spectrals / thermals / canopies / leafbios ...
//       → 由各模式把这些数组上传到 GPU 缓冲。名称到下标的映射存于 *Names 字典。
// 与其他文件关系：compo.h 声明；structs.h/structs_cg.h 定义 Spectral、Thermal、OptCoeff 等；
//       soil_tir_emissivity.h 提供土壤热红外反射率；shader/lidf_common.h 提供叶倾角分布函数。
// 约定：光谱数组按“材质主序、波长次序”扁平存放（每个材质占 sensorxml.waves.size() 个元素）；
//       波长 >50 视为 nm，<=50 视为 μm；热红外波段指波长 >2.5 μm；
//       N1(=2001) 是 PROSPECT/BSM 系数表的波长点数（见 structs.h）。
// ==========================================================================

//
// Created by admin on 2024/1/24.
//

#include "compo.h"

#include "../optics/leaf_optics.h"
#include "../optics/bsm_soil.h"

#include "../physics/soil_tir_emissivity.h"
#include "../shader/histream/lidf_common.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

// 模块：本文件内部辅助函数（匿名命名空间，不对外暴露）。
namespace {
// 作用：由冠层的 LIDFa/LIDFb 填写 13 个 SAIL 倾角类频率 lidf 与 32 个投影值 diffuseG。
// 输入：冠层参数副本 canopy、冠层名 name（仅用于警告信息）；输出：更新后的 Canopy（按值返回）。
// 说明：diffuseG[k] 是 G 在 |cosθ|=(2k+1)/64（把 [0,1] 等分 32 段的段中心）处的取值，
//       供 GPU 做漫射项积分；下面几种“旧行为”分支保证旧工程结果不变。
// Derive the SAIL leaf inclination class frequencies of a turbid canopy.
// They define G(Omega) and the area scattering phase function on the GPU.
// lidfValid stays 0 (constant G, spherical-shaped Gamma scaled by G/0.5) for
//   * rigid bodies and participating media (structureType != 0),
//   * LIDFa = LIDFb = 0, the "not specified" placeholder of older projects
//     and presets: the user G is used as before,
//   * LIDFa > 1, the SCOPE convention for the exact spherical distribution:
//     G = 0.5 and the Ross closed form, i.e. exactly the former model,
//   * parameters outside the SAIL domain |a| + |b| <= 1 (warning).
Canopy withLeafAngles(Canopy canopy, const std::string& name)
{
    // 步骤 1：先复位为“常数 G”状态（lidfValid=0，lidf 清零，diffuseG 全取用户 G）。
    canopy.lidfValid = 0;
    for (float& value : canopy.lidf) value = 0.0f;
    if (canopy.structureType == 0 && std::isfinite(canopy.LIDFa) && canopy.LIDFa > 1.0f)
        canopy.G = 0.5f;
    for (float& value : canopy.diffuseG) value = canopy.G;
    // 步骤 2：刚体/参与介质，以及 LIDFa=LIDFb=0 或 LIDFa>1 的情形，保留常数 G，直接返回。
    if (canopy.structureType != 0) return canopy;
    if (canopy.LIDFa == 0.0f && canopy.LIDFb == 0.0f) return canopy;
    if (std::isfinite(canopy.LIDFa) && canopy.LIDFa > 1.0f) return canopy;
    // 步骤 3：参数在 SAIL 域内则启用 LIDF，并按 G(mu) 预先算好 32 个 diffuseG；否则警告并回退常数 G。
    if (lidf::sailLeafAngleFrequencies(canopy.LIDFa, canopy.LIDFb, canopy.lidf)) {
        canopy.lidfValid = 1;
        for (int k = 0; k < 32; ++k)
            canopy.diffuseG[k] = lidf::lidfProjection(canopy.lidf, (2.0f * k + 1.0f) / 64.0f);
    } else {
        std::cerr << "Warning: canopy '" << name << "' LIDFa=" << canopy.LIDFa
                  << " LIDFb=" << canopy.LIDFb
                  << " is outside the SAIL domain (|a|+|b|<=1); using constant G="
                  << canopy.G << " with a spherical phase function." << std::endl;
    }
    return canopy;
}

// 作用：把值限幅到 [0,1]；非有限值（NaN/Inf）先替换为 fallback。用于反射率/透射率。
float bounded(float value, float fallback)
{
    return std::clamp(std::isfinite(value) ? value : fallback, 0.0f, 1.0f);
}

// 作用：波长单位归一：>50 视为 nm 转 μm，否则认为已是 μm（兼容旧工程用 μm 写波长）。
float wavelengthMicrometres(float wavelength)
{
    return wavelength > 50.0f ? wavelength / 1000.0f : wavelength;
}

// 作用：波长单位归一：(0,50] 视为 μm 转 nm，否则认为已是 nm。
float wavelengthNanometres(float wavelength)
{
    return wavelength > 0.0f && wavelength <= 50.0f ? wavelength * 1000.0f : wavelength;
}

// 作用：把一行文本按逗号/分号/空白切分成浮点数；忽略非有限值，遇到非数字停止。
std::vector<float> parseSpectrumRow(std::string line)
{
    std::replace(line.begin(), line.end(), ',', ' ');
    std::replace(line.begin(), line.end(), ';', ' ');
    std::vector<float> values;
    std::istringstream stream(line);
    float value = 0.0f;
    while (stream >> value) if (std::isfinite(value)) values.push_back(value);
    return values;
}

// 作用：读取导入的光谱 TXT 文件。格式：# 开头为注释；第 1 行波长，第 2 行反射率，
//       可选第 3 行透射率（各行元素个数必须相同，至少 2 个波长）。
// 输出：按波长升序排好的 wavelengths（nm）、reflectance、transmittance（无第 3 行时为 0）。
// 异常：文件打不开、行数/长度不符、波长重复时抛 std::runtime_error。
void readSpectrumFile(const std::string& path, std::vector<float>& wavelengths,
                      std::vector<float>& reflectance, std::vector<float>& transmittance)
{
    // DEFERRED[中] 安全: std::ifstream 以窄字符 std::string 路径打开，在 Windows 上按 ANSI 代码页解析，UTF-8 编码或含代码页外字符的中文路径会打开失败；理由：需窄字符路径改 u8path 全链路（含 fileio/atmosphere_lut 各处 ifstream），超出本轮范围，未改。
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open imported spectrum: " + path);
    std::vector<std::vector<float>> rows;
    std::string line;
    while (std::getline(input, line)) {
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        auto values = parseSpectrumRow(line);
        if (!values.empty()) rows.push_back(std::move(values));
    }
    if (rows.size() < 2U || rows.size() > 3U || rows[0].size() < 2U ||
        rows[1].size() != rows[0].size() ||
        (rows.size() == 3U && rows[2].size() != rows[0].size())) {
        throw std::runtime_error("Imported spectrum must contain wavelength and reflectance rows, plus optional transmittance row: " + path);
    }
    std::vector<std::pair<float, std::size_t>> order;
    for (std::size_t index = 0; index < rows[0].size(); ++index)
        order.emplace_back(wavelengthNanometres(rows[0][index]), index);
    std::sort(order.begin(), order.end());
    wavelengths.clear(); reflectance.clear(); transmittance.clear();
    for (const auto& entry : order) {
        if (!wavelengths.empty() && entry.first <= wavelengths.back())
            throw std::runtime_error("Imported spectrum wavelengths must be unique: " + path);
        wavelengths.push_back(entry.first);
        reflectance.push_back(rows[1][entry.second]);
        transmittance.push_back(rows.size() == 3U ? rows[2][entry.second] : 0.0f);
    }
}

// 作用：在 (wavelengths[nm], values) 上对目标波长做线性插值。
// 边界：目标波长超出范围取端点值（不外推）；values 为空返回 fallback；
//       仅 1 个点则返回该点；两数组长度不一致时取较短长度并只警告一次。
float interpolateValue(const std::vector<float>& wavelengths,
                       const std::vector<float>& values, float wavelength, float fallback,
                       const std::string& label)
{
    if (values.empty()) return fallback;
    const std::size_t count = std::min(wavelengths.size(), values.size());
    if (values.size() > 1U && values.size() != wavelengths.size()) {
        static std::once_flag mismatchWarned;
        std::call_once(mismatchWarned, [&] {
            std::cerr << "WARNING: spectrum length mismatch for material '" << label << "': "
                      << wavelengths.size() << " wavelengths vs " << values.size()
                      << " values; interpolating over the shorter length" << std::endl;
        });
    }
    if (count == 0U) return fallback;
    if (count == 1U) return values.front();
    const float target = wavelengthNanometres(wavelength);
    if (target <= wavelengths.front()) return values.front();
    if (target >= wavelengths[count - 1U]) return values[count - 1U];
    const auto upper = std::upper_bound(wavelengths.begin(),
                                        wavelengths.begin() + static_cast<std::ptrdiff_t>(count), target);
    const std::size_t right = static_cast<std::size_t>(upper - wavelengths.begin());
    const std::size_t left = right - 1U;
    const float span = wavelengths[right] - wavelengths[left];
    const float weight = span > 0.0f ? (target - wavelengths[left]) / span : 0.0f;
    return values[left] + (values[right] - values[left]) * weight;
}
}


// 模块：RayTracing 模式的光学与热属性准备。
// 输入：fileio 里的 RaytracingXml（spectralxmls、thermalxmls、sensorxml.waves）。
// 输出：raytracingio->m_meshio 的 spectrals（材质主序、每材质 waves.size() 个）、spectralNames、
//       thermals、thermalNames。
// 说明：非温度传感器时额外追加名为 "None" 的 300 K 占位热属性，保证描述符绑定的缓冲非空。
bool Compo::createCompOptical(std::shared_ptr<FileIO> &fileio, std::shared_ptr<RaytracingIO> &raytracingio)
{
    auto &meshio = raytracingio->m_meshio;
    meshio->spectrals.clear();
    meshio->spectralNames.clear();
    int materialId = 0;
    for (const auto& material : fileio->m_pRaytracingXml->spectralxmls) {
        meshio->spectralNames[material.spectralName] = materialId++;
        const auto values = resolveSpectrals(material, fileio->m_pRaytracingXml->sensorxml.waves,
                                             fileio->m_pRaytracingXml->sensorxml.waves,
                                             raytracingio->m_defined->m_fluspectCoeff);
        meshio->spectrals.insert(meshio->spectrals.end(), values.begin(), values.end());
    }

    meshio->thermals.clear();
    meshio->thermalNames.clear();
    int thermalId = 0;
    for (const auto &thermalxml : fileio->m_pRaytracingXml->thermalxmls) {
        meshio->thermals.push_back(Thermal{thermalxml.sunlitTemperature, thermalxml.shadedTemperature});
        meshio->thermalNames[thermalxml.thermalName] = thermalId++;
    }
    // DEFERRED[低] Bug: 仅在非温度传感器时追加 "None" 占位热属性；温度传感器且未配置任何 thermal 时 thermals 为空，后续按固定描述符绑定上传空缓冲，VoxelRT 版本则完全没有占位；理由：需与 VoxelRT 描述符/上传侧一并修改，且新增默认温度属物理常量，不属本轮允许项。
    if (!fileio->m_pRaytracingXml->sensorxml.isTemperature) {
        // 2026-12-08 参数统一：占位热状态 300/300 → 305/295 K（工程 JSON thermal 缺省）。
        meshio->thermals.push_back(Thermal{305.0f, 295.0f});
        meshio->thermalNames["None"] = thermalId;
    }
    return true;
}

// 模块：VoxelRT 模式的光学、热属性与冠层准备。
// 输入：VoxelrtXml；输出：modelio->m_meshio 的 spectrals/thermals/canopies 及对应 Names 字典。
// 说明：与 RayTracing 重载相比，多了冠层（经 withLeafAngles 填写叶倾角分布）、且无 "None" 占位热属性。
bool Compo::createCompOptical(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelrtIO> &modelio)
{
    auto &meshio = modelio->m_meshio;
    meshio->spectrals.clear();
    meshio->spectralNames.clear();
    int materialId = 0;
    for (const auto& material : fileio->m_pVoxelrtXml->spectralxmls) {
        meshio->spectralNames[material.spectralName] = materialId++;
        const auto values = resolveSpectrals(material, fileio->m_pVoxelrtXml->sensorxml.waves,
                                             fileio->m_pVoxelrtXml->sensorxml.waves,
                                             modelio->m_defined->m_fluspectCoeff);
        meshio->spectrals.insert(meshio->spectrals.end(), values.begin(), values.end());
    }

    meshio->thermals.clear();
    meshio->thermalNames.clear();
    int thermalId = 0;
    for (const auto &thermalxml : fileio->m_pVoxelrtXml->thermalxmls) {
        meshio->thermals.push_back(Thermal{thermalxml.sunlitTemperature, thermalxml.shadedTemperature});
        meshio->thermalNames[thermalxml.thermalName] = thermalId++;
    }

    meshio->canopies.clear();
    meshio->canopyNames.clear();
    int canopyId = 0;
    for (const auto &canopyxml : fileio->m_pVoxelrtXml->canopyxmls) {
        meshio->canopies.push_back(withLeafAngles(canopyxml.canopy, canopyxml.canopyName));
        meshio->canopyNames[canopyxml.canopyName] = canopyId++;
    }

    // 水体光学参数（2026-12-11）：VoxelRT 的水面 Cox–Munk/菲涅耳（water_brdf.glsl）读 waterSets 的
    // brdfModel、折射率、斜率方差、漫反射份额。此前这里不建 waterSets，缓冲只有一个缺省占位项（brdfModel 0），
    // 水体按朗伯渲染、没有耀斑，并告警“unknown water property name”。现在与 VoxelEB（createCompProperty）
    // 一样按材质表建立；没有水体材质时仍由 voxelrt/buffer.cpp 补一个占位项。
    meshio->watersets.clear();
    meshio->watersetNames.clear();
    // 与 VoxelEB 同一土壤映射，避免真实存在的背景材质在 VoxelRT 建场时回退到索引 0。
    meshio->soilsets.clear();
    meshio->soilsetNames.clear();
    int waterId = 0;
    for (const auto &propxml : fileio->m_pVoxelrtXml->propxmls) {
        if (propxml.type == Type::SOIL || propxml.type == Type::BUILDING) {
            meshio->soilsetNames.emplace(propxml.name, int(meshio->soilsets.size()));
            meshio->soilsets.push_back(propxml.soilset);
        }
        if (propxml.type != Type::WATER) continue;
        meshio->watersets.push_back(propxml.waterset);
        meshio->watersetNames[propxml.name] = waterId++;
    }
    return true;
}

// Resolve source spectra onto the solver's requested wavelengths.
std::vector<Spectral> Compo::resolveSpectrals(const SpectralXml& material,
                                              const std::vector<float>& outputWavelengths,
                                              const std::vector<float>& customWavelengths,
                                              const OptCoeff& coefficients)
{
    // 步骤 1：根据材质类型取得“源光谱”（波长 nm、反射率、透射率三个数组）。
    std::vector<float> sourceWavelengths;
    std::vector<float> sourceReflectance;
    std::vector<float> sourceTransmittance;

    if (material.type == spectralType::LIBERTY || material.type == spectralType::PROSPECT) {
        leafoptics::Spectrum modeled;
        if (material.type == spectralType::LIBERTY) {
            modeled = leafoptics::needleSpectrum(material.needle);
            sourceWavelengths.resize(modeled.reflectance.size());
            for (std::size_t i = 0; i < sourceWavelengths.size(); ++i)
                sourceWavelengths[i] = static_cast<float>(leafoptics::firstWavelength + i);
        } else {
            if (coefficients.wl_.size() < N1 || coefficients.nr_.size() < N1 ||
                coefficients.kdm_.size() < N1 || coefficients.kab_.size() < N1 ||
                coefficients.kw_.size() < N1 || coefficients.ks_.size() < N1) {
                throw std::runtime_error("PROSPECT coefficients are unavailable for material: " + material.spectralName);
            }
            const auto& leaf = material.fp;
            // 2026-12-16：Car / Anth（缺省 0 时 prospect 不用 kca / kcant，与原 5 参数逐位相同）。
            modeled = leafoptics::prospect(
                {coefficients.nr_, coefficients.kab_, coefficients.kw_, coefficients.kdm_, coefficients.ks_,
                 &coefficients.kca_, &coefficients.kcant_},
                {leaf.Cab, leaf.Cw, leaf.Cdm, leaf.Cs, leaf.N, leaf.Car, leaf.Anth});
            sourceWavelengths.reserve(modeled.reflectance.size());
            for (std::size_t i = 0; i < modeled.reflectance.size(); ++i)
                sourceWavelengths.push_back(wavelengthNanometres(coefficients.wl_[i]));
        }
        sourceReflectance = std::move(modeled.reflectance);
        sourceTransmittance = std::move(modeled.transmittance);
    } else if (material.type == spectralType::BSM) {
        if (coefficients.wl_.size() < N1 || coefficients.gsv1_.size() < N1 ||
            coefficients.gsv2_.size() < N1 || coefficients.gsv3_.size() < N1 ||
            coefficients.kw_.size() < N1 || coefficients.nw_.size() < N1) {
            throw std::runtime_error("BSM coefficients are unavailable for material: " + material.spectralName);
        }
        std::vector<Spectral> modeled;
        bsm(coefficients, material.bsm, modeled);
        sourceWavelengths.reserve(modeled.size());
        sourceReflectance.reserve(modeled.size());
        sourceTransmittance.reserve(modeled.size());
        for (std::size_t i = 0; i < modeled.size(); ++i) {
            sourceWavelengths.push_back(wavelengthNanometres(coefficients.wl_[i]));
            sourceReflectance.push_back(modeled[i].reflectance);
            sourceTransmittance.push_back(modeled[i].transmittance);
        }
    } else if (material.type == spectralType::OTHER) {
        if (material.path.empty()) throw std::runtime_error("Imported spectrum path is empty for material: " + material.spectralName);
        readSpectrumFile(material.path, sourceWavelengths, sourceReflectance, sourceTransmittance);
    } else {
        sourceWavelengths.reserve(customWavelengths.size());
        for (float wavelength : customWavelengths)
            sourceWavelengths.push_back(wavelengthNanometres(wavelength));
        sourceReflectance = material.reflectances;
        sourceTransmittance = material.transmittance;
    }

    // 步骤 2：逐目标波长重采样。
    std::vector<Spectral> resolved;
    resolved.reserve(outputWavelengths.size());
    for (float wavelength : outputWavelengths) {
        // 热红外（>2.5 μm）不做光谱插值，用材质的平坦热红外反射率/透射率；
        // BSM 土壤的反射率随含水量变化（tirReflectance），其余材质用 refl_tir（非法值回退 0.025，2026-12-08 参数统一，原 0.05）。
        if (wavelengthMicrometres(wavelength) > 2.5f) {
            // Soil TIR optics follow the material water content: the reflectance
            // falls and the emissivity rises as the soil gets wetter. Only the
            // BSM model carries a soil water content, so leaves, custom panels
            // and imported spectra keep their flat TIR value.
            const float reflectance = material.type == spectralType::BSM
                ? soiloptics::tirReflectance(material.refl_tir, material.tau_tir,
                                             material.refl_tir_wet, material.bsm.SMC)
                : bounded(material.refl_tir, 0.025f);
            resolved.push_back(Spectral{reflectance,
                std::min(bounded(material.tau_tir, 0.0f), 1.0f - reflectance)});
            continue;
        }
        // 太阳反射波段：线性插值并限幅；高光比例/粗糙度仅在材质启用镜面时传入。
        const float reflectance = bounded(interpolateValue(
            sourceWavelengths, sourceReflectance, wavelength, 0.2f, material.spectralName), 0.2f);
        const float transmittance = std::min(bounded(interpolateValue(
            sourceWavelengths, sourceTransmittance, wavelength, 0.0f, material.spectralName), 0.0f),
            1.0f - reflectance);
        resolved.push_back(Spectral{reflectance, transmittance,
            material.specularEnabled ? material.specularFraction : 0.0f,
            material.specularRoughness});
    }
    return resolved;
}


// 模块：VoxelEB 模式的属性准备（热属性、光谱、冠层、叶/土/水参数）。
// 输入：VoxelebXml；输出：modelio->m_meshio 的 thermals、spectrals（传感器波长）、
//       fixedSpectrals（能量平衡用的材质光谱：短波 400–2400 nm，每 1 nm 一点，末项为热红外 10500 nm）、
//       canopies、leafbios、soilsets、watersets 及对应 Names 字典。
// 说明：VoxelEB 描述符布局固定，各类属性为空时追加占位项，避免空缓冲。
// 返回：成功返回 true（与 createCompOptical 一致；此前成功路径返回 false，三个调用点均不检查返回值）。
bool Compo::createCompProperty(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio) {

    auto & meshio = modelio->m_meshio;
    auto & definedio = modelio->m_defined;
    meshio->thermals.clear();
    meshio->thermalNames.clear();
    int thermalId = 0;
    for (const auto &thermalxml : fileio->m_pVoxelebXml->thermalxmls) {
        meshio->thermals.push_back(Thermal{
            thermalxml.sunlitTemperature,
            thermalxml.shadedTemperature
        });
        meshio->thermalNames.insert({thermalxml.thermalName, thermalId++});
    }
    // 步骤 1：热属性；没有任何热属性时放一个 305/295 K 的占位（2026-12-08 参数统一，原 300/300 K）。
    if (meshio->thermals.empty()) {
        meshio->thermals.push_back(Thermal{305.0f, 295.0f});
        meshio->thermalNames.insert({"__default_thermal", 0});
    }

    meshio->spectrals.clear();
    meshio->fixedSpectrals.clear();
    meshio->spectralNames.clear();
    // 步骤 2：光谱——同一材质分别在传感器波长与固定波长（400..2400 nm 逐 1 nm，加 10500 nm）上解析。
    std::vector<float> fixedWavelengths;
    fixedWavelengths.reserve(N1 + 1);
    for (int index = 0; index < N1; ++index) fixedWavelengths.push_back(400.0f + index);
    fixedWavelengths.push_back(10500.0f);
    int id = 0;
    for (const auto& spectralxml : fileio->m_pVoxelebXml->spectralxmls) {
        const auto sensorValues = resolveSpectrals(
            spectralxml, fileio->m_pVoxelebXml->sensorxml.waves,
            fileio->m_pVoxelebXml->sensorxml.waves, definedio->m_fluspectCoeff);
        const auto fixedValues = resolveSpectrals(
            spectralxml, fixedWavelengths, fileio->m_pVoxelebXml->sensorxml.waves,
            definedio->m_fluspectCoeff);
        meshio->spectrals.insert(meshio->spectrals.end(), sensorValues.begin(), sensorValues.end());
        meshio->fixedSpectrals.insert(meshio->fixedSpectrals.end(), fixedValues.begin(), fixedValues.end());
        meshio->spectralNames.insert({spectralxml.spectralName, id++});
    }

    // DEFERRED[低] Bug: canopies/leafbios/soilsets/watersets 及其 Names 映射在追加前未 clear（thermals/spectrals 却清了），重复调用会产生重复条目且 map.insert 不覆盖旧 ID；理由：属 createCompProperty 生命周期/初始化重构，不属本轮允许的缺陷类别，未改。
    id = 0;
    // 步骤 3：冠层（含叶倾角分布）。
    for(auto &canopyxml: fileio->m_pVoxelebXml->canopyxmls){
        meshio->canopies.push_back(withLeafAngles(canopyxml.canopy, canopyxml.canopyName));
        meshio->canopyNames.insert({canopyxml.canopyName,id});
        id++;
    }

    // The VoxelEB descriptor layout is fixed, so water-only scenes still need
    // valid placeholder buffers for resources unused by water shaders.
    if (meshio->canopies.empty()) {
        meshio->canopies.push_back(Canopy{});
        meshio->canopyNames.insert({"__default_canopy", 0});
    }

    // 步骤 4：按类型把属性分到三套数组：植被→leafbios，土壤/建筑→soilsets，水体→watersets；
    //         id1/id2/id3 分别是各数组内的下标。
    int id1 = 0,id2 = 0,id3 = 0;
    for(auto &propxml: fileio->m_pVoxelebXml->propxmls){

        if(propxml.type == Type::VEGETATION) {
            meshio->leafbios.push_back(propxml.leafbio);
            meshio->leafbioNames.insert({propxml.name, id1});
            id1++;
        }
        else if(propxml.type == Type::SOIL || propxml.type == Type::BUILDING){
            meshio->soilsets.push_back(propxml.soilset);
            meshio->soilsetNames.insert({propxml.name, id2});
            id2++;
        }
        else if(propxml.type == Type::WATER){
            meshio->watersets.push_back(propxml.waterset);
            meshio->watersetNames.insert({propxml.name, id3});
            id3++;
        }
    }

    if (meshio->leafbios.empty()) {
        meshio->leafbios.push_back(LeafBio{});
        meshio->leafbioNames.insert({"__default_leaf", 0});
    }
    if (meshio->soilsets.empty()) {
        meshio->soilsets.push_back(SoilSet{});
        meshio->soilsetNames.insert({"__default_soil", 0});
    }

    // Descriptor bindings are fixed; keep compatibility with scenes that have no water.
    // 2026-12-08 参数统一：占位水体混合层 1.0 → 2 m（与 JSON 回退、新建工程一致；无水体时不参与计算）。
    if (meshio->watersets.empty()) {
        meshio->watersets.push_back(WaterSet{0.0f, 4.186e6f, 2.0f, 1.0f});
        meshio->watersetNames.insert({"water", 0});
    }

    // 返回约定与 createCompOptical 统一：成功返回 true（唯一调用点 voxeleb.cpp 不检查返回值，无行为影响）。
    return true;
}



// 作用：土壤 BSM（Brightness-Shape-Moisture，Verhoef 等，参考 SCOPE 实现）湿土反射率。
// 输入：bsmCoeff（GSV 基函数 gsv1/2/3_、水吸收 kw_、水折射率 nw_）；
//       BSMParam：BSMBrightness、BSMlat/BSMlon（光谱形状的球坐标，度）、SMC（土壤含水量）。
// 输出：spectrals 先清空，再逐波长追加 {rwet, 0}（土壤不透射；与 fluspect 一致，开头清空输出向量）。
// 方法：加权合成三条 GSV 基光谱得到干土反射率，再调用 leafoptics::soilwatReflectance 计算水膜影响下的湿土反射率。
void Compo::bsm(const OptCoeff& bsmCoeff,BSMParam bsm,std::vector<Spectral>& spectrals){

    spectrals.clear();

    const std::vector<float> &gsv1_ = bsmCoeff.gsv1_;
    const std::vector<float> &gsv2_ = bsmCoeff.gsv2_;
    const std::vector<float> &gsv3_ = bsmCoeff.gsv3_;
    const std::vector<float> &kw_ = bsmCoeff.kw_;
    const std::vector<float> &nw_ = bsmCoeff.nw_;

    float B = bsm.BSMBrightness;
    float lat = bsm.BSMlat;
    float lon = bsm.BSMlon;
    // 2026-12-08 公式统一（规范 §1.12）：湿土反射率改为调用与 st（shared/imaging/physics/optics.cpp）共用的
    // SCOPE soilwat 单波长内核 leafoptics::soilwatReflectance（shared/optics/bsm_soil.h）：k = 1..6 层水膜 Poisson 混合、
    // 双程水膜透过率，SMC 先经 normalizeSoilMoisture 限幅到 [0.05, 0.55] m³/m³。
    // 旧闭式 rdry·e^−μ + Rw(1−e^−μ) + Radd(e^{twμ}−1)e^−μ（单程 tw、Radd 不含 tw、不截断）删除，
    // 它在 SWIR 偏高 7–28 %（formula-inventory A8）。
    float rd = 3.1415926/180.0;

    // 步骤 2：由 (B, lat, lon) 得到三个 GSV 权重 f1/f2/f3，再逐波长合成干土反射率 rdry。
    float f1 = B * sin(lat*rd);
    float f2 = B * cos(lat*rd)* sin(lon*rd);
    float f3 = B * cos(lat*rd) * cos(lon*rd);

    const std::size_t count = std::min({gsv1_.size(), gsv2_.size(), gsv3_.size(),
                                        kw_.size(), nw_.size()});
    spectrals.reserve(count);
    for(std::size_t k =0;k<count;k++) {
        const float rdry = gsv1_[k]*f1+gsv2_[k]*f2+gsv3_[k]*f3;
        // 步骤 3：逐波长湿土反射率（共用 soilwat）。
        spectrals.push_back(Spectral{leafoptics::soilwatReflectance(rdry, kw_[k], nw_[k], bsm.SMC), 0});
    }
}
