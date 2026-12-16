#pragma once

// ==========================================================================
// 文件：voxel_sensitivity.h
// 功能：2026-12-16：VoxelEB 热启动切线敏感度 control.voxelSensitivity 的共用部分（GPU voxeleb.cpp 与原生 CPU
//   cpu_canopy_run.h 共用）：组掩膜（与三维栅格参数同一读取 surface_raster::loadField，最近邻）、逐体元选择、中心差分
//   影像与 sensitivity/index.json。做法同 FacetEB control.facetSensitivity（docs/differentiable-inversion-and-surrogate.md
//   第 2 节 G2a）：只在最后一个节点（过境节点）；节点按原流程收敛、出原产品后，每组从收敛态热启动，两侧（θ(1±h) 或
//   T±h）各做固定 K 次耦合迭代（不按收敛判据退出），各成像一次，写 (Y₊ − Y₋)/(2h)：相对参数为 dY/d ln θ，气温为 dY/dK。
//   节点间热历史冻结（温度历史取上一节点）；w*、场景显热、1/L（及街谷气温）冻结在收敛值。
// 参数：0 soilMoisture（相对；mask 列的背景土壤体元含水量；阻抗 / 热性质 / 发射率 / BSM 逐列光谱行随之变化，
//   逐列光谱可用时重算短波）| 1 vcmax（相对；mask 列的植被体元）| 2 airTemperature（绝对 K，全场）| 3 windScale（相对，全场）。
// ==========================================================================

#include "../shared/geometry/surface_raster.h"
#include "voxelebio.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace histream::voxeleb::sensitivity {

using Group = SettingXml::VoxelSensitivityGroup;

inline const char* parameterName(int parameter)
{
    switch (parameter) {
    case 0: return "soilMoisture";
    case 1: return "vcmax";
    case 2: return "airTemperature";
    default: return "windScale";
    }
}
inline bool relative(int parameter) { return parameter != 2; }
inline bool configured(const SettingXml& settings) { return !settings.voxelSensitivityGroups.empty(); }

// 背景土壤体元（meshId 0 且类型 SOIL，与三维栅格参数土壤同一判据）与植被体元（类型 VEGETATION）。
inline bool soilVoxel(const VoxelebIO& scene, std::size_t i)
{
    const auto& v = scene.m_voxelio->voxellinks[i];
    if (v.instanceId < 0 || std::size_t(v.instanceId) >= scene.m_instanceio->instanceLinks.size()) return false;
    const auto meshId = scene.m_instanceio->instanceLinks[std::size_t(v.instanceId)].meshId;
    return meshId == 0 && !scene.m_meshio->meshLinks.empty() && scene.m_meshio->meshLinks[0].type == int(Type::SOIL);
}
inline bool leafVoxel(const VoxelebIO& scene, std::size_t i)
{
    const auto& v = scene.m_voxelio->voxellinks[i];
    if (!v.isValid || v.instanceId < 0 || std::size_t(v.instanceId) >= scene.m_instanceio->instanceLinks.size()) return false;
    const auto meshId = scene.m_instanceio->instanceLinks[std::size_t(v.instanceId)].meshId;
    return std::size_t(meshId) < scene.m_meshio->meshLinks.size() &&
           scene.m_meshio->meshLinks[std::size_t(meshId)].type == int(Type::VEGETATION);
}

// 组的逐体元选择（1 = 被扰动）。mask 读不了 / 全为 0 时返回空并写 warning（该组跳过）。
inline std::vector<unsigned char> voxelSelection(const Group& group, const VoxelebIO& scene, const Background& background,
                                                 std::vector<std::string>& warnings)
{
    const auto& links = scene.m_voxelio->voxellinks;
    std::vector<unsigned char> selected(links.size(), 0);
    if (group.parameter == 2 || group.parameter == 3) { std::fill(selected.begin(), selected.end(), 1); return selected; }
    const auto grid = surface_raster::columnGrid(background, scene.voxelSize_XZY.x, scene.voxelSize_XZY.z, scene.stepsize_surface);
    std::vector<unsigned char> columns;
    if (!group.maskFile.empty()) {
        surface_raster::Field field;
        field.key = "voxelSensitivity." + group.name + ".mask";
        field.present = field.fromFile = true;
        field.file = group.maskFile;
        field.band = group.maskBand;
        field.bilinear = false;
        const auto raster = surface_raster::loadField(field, grid, field.key, -1.0e30, 1.0e30, warnings);
        if (!raster.valid()) {
            warnings.push_back("voxelSensitivity 组 " + group.name + " 的 mask 读不了，已跳过");
            return {};
        }
        columns.resize(grid.size());
        for (std::size_t k = 0; k < columns.size(); ++k) {
            const float v = raster.layers.front()[k];
            columns[k] = std::isfinite(v) && v >= 0.5f ? 1 : 0;
        }
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < links.size(); ++i) {
        const bool kind = group.parameter == 0 ? soilVoxel(scene, i) : leafVoxel(scene, i);
        if (!kind) continue;
        if (!columns.empty()) {
            const auto& v = links[i];
            if (!grid.inside(v.voxelId.x, v.voxelId.z) || !columns[grid.column(v.voxelId.x, v.voxelId.z)]) continue;
        }
        selected[i] = 1;
        ++count;
    }
    if (count == 0) {
        warnings.push_back("voxelSensitivity 组 " + group.name + "（" + parameterName(group.parameter) +
                           "）没有被选中的" + (group.parameter == 0 ? "背景土壤" : "植被") + "体元，已跳过");
        return {};
    }
    return selected;
}

// 土壤含水量的材质值（体积分数；> 1 视为百分数），与 beginSurfaceRasters 的回落值同一换算。
inline float materialMoisture(const VoxelebIO& scene)
{
    const auto& mesh = *scene.m_meshio;
    if (mesh.meshLinks.empty() || mesh.meshLinks[0].bioId < 0 || std::size_t(mesh.meshLinks[0].bioId) >= mesh.soilsets.size())
        return 0.25f;
    const float smc = mesh.soilsets[std::size_t(mesh.meshLinks[0].bioId)].smc;
    return smc > 1.0f ? smc * 0.01f : smc;
}
inline float saturation(const VoxelebIO& scene)
{
    const auto& mesh = *scene.m_meshio;
    if (mesh.meshLinks.empty() || mesh.meshLinks[0].bioId < 0 || std::size_t(mesh.meshLinks[0].bioId) >= mesh.soilsets.size())
        return 0.45f;
    const float value = mesh.soilsets[std::size_t(mesh.meshLinks[0].bioId)].SatWater;
    return std::clamp(value > 1.0f ? value * 0.01f : value, 0.05f, 1.0f);
}

// 中心差分：(plus − minus)/(2h)。任一侧非有限，或两侧都为 0（无数据像元）时写 0。
inline std::vector<float> derivative(const std::vector<float>& plus, const std::vector<float>& minus, double step)
{
    std::vector<float> out(plus.size(), 0.0f);
    for (std::size_t i = 0; i < plus.size() && i < minus.size(); ++i) {
        if (!std::isfinite(plus[i]) || !std::isfinite(minus[i]) || (plus[i] == 0.0f && minus[i] == 0.0f)) continue;
        out[i] = float((double(plus[i]) - double(minus[i])) / (2.0 * step));
    }
    return out;
}

// 写 sensitivity/<name>_<原产品文件名>（与原影像同尺寸、同波段顺序）。经临时目录调用 FileIO::writeTIFData，再改名。
inline std::string writeImage(FileIO& fileio, const std::string& projectDir, const std::string& name, const std::vector<float>& data,
                              int width, int height, int bands, const Angle& angle, float time, const std::string& suffix,
                              int kpos, const std::vector<std::string>& bandNames)
{
    namespace fs = std::filesystem;
    const fs::path directory = fs::u8path(projectDir) / "sensitivity";
    const fs::path temporary = directory / (".tmp-" + name);
    std::error_code error;
    fs::remove_all(temporary, error);
    fs::create_directories(temporary, error);
    // 临时名带组名后缀，避免与原产品同名触发 FileIO 的“本次运行已写过”改名（_N<k>）。
    if (!fileio.writeTIFData(temporary.u8string(), data.data(), width, height, bands, angle, time, suffix + "_" + name, kpos, false,
                             bandNames))
        throw std::runtime_error("sensitivity GeoTIFF output failed");
    const std::string target = name + "_" + FileIO::observationTiffName(angle, time, suffix, kpos);
    for (const auto& entry : fs::directory_iterator(temporary)) {
        if (entry.path().extension() != ".tif") continue;
        fs::rename(entry.path(), directory / target, error);
        if (error) throw std::runtime_error("cannot move sensitivity GeoTIFF: " + error.message());
        break;
    }
    fs::remove_all(temporary, error);
    return target;
}

struct Record {
    std::string name, parameter, status{"ok"}, message;
    double step{}, seconds{};
    std::size_t voxels{};
    bool spectraRecomputed{false};
    std::vector<std::string> files;
};

inline std::string jsonText(const std::string& text)
{
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') out << '\\' << char(c);
        else if (c == '\n') out << "\\n";
        else if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else out << char(c);
    }
    out << '"';
    return out.str();
}

// sensitivity/index.json：组、参数、步长、迭代数、耗时、文件、局限说明。写失败只 warning。
inline void writeIndex(const std::string& projectDir, const std::string& backend, int node, float time, int iterations,
                       double nodeSeconds, const std::vector<Record>& records, const std::vector<std::string>& warnings)
{
    namespace fs = std::filesystem;
    try {
        const fs::path directory = fs::u8path(projectDir) / "sensitivity";
        fs::create_directories(directory);
        std::ofstream out(directory / "index.json", std::ios::trunc);
        out << std::setprecision(10);
        out << "{\n  \"kind\": \"voxeleb-warm-start-sensitivity\",\n  \"schemaVersion\": 1,\n  \"backend\": " << jsonText(backend)
            << ",\n  \"node\": " << node << ",\n  \"time\": " << time << ",\n  \"iterations\": " << iterations
            << ",\n  \"nodeSolveSeconds\": " << nodeSeconds
            << ",\n  \"derivative\": \"(Y(+h) - Y(-h)) / (2h); relative parameters: dY/dln(theta), airTemperature: dY/dK; "
               "bands and pixel layout as the product image (brightness temperature K for thermal bands when sensor.temperature)\""
            << ",\n  \"frozen\": [\"temperature history of previous nodes\", \"scene Obukhov length 1/L\", "
               "\"scene convective velocity w* and sensible heat\", \"urban canyon air temperature\"]"
            << ",\n  \"groups\": [";
        for (std::size_t g = 0; g < records.size(); ++g) {
            const auto& r = records[g];
            out << (g ? "," : "") << "\n    {\"name\": " << jsonText(r.name) << ", \"parameter\": " << jsonText(r.parameter)
                << ", \"step\": " << r.step << ", \"units\": " << jsonText(r.parameter == "airTemperature" ? "per K" : "per ln(theta)")
                << ", \"voxels\": " << r.voxels << ", \"spectraRecomputed\": " << (r.spectraRecomputed ? "true" : "false")
                << ", \"seconds\": " << r.seconds << ", \"status\": " << jsonText(r.status);
            if (!r.message.empty()) out << ", \"message\": " << jsonText(r.message);
            out << ", \"files\": [";
            for (std::size_t f = 0; f < r.files.size(); ++f) out << (f ? ", " : "") << jsonText(r.files[f]);
            out << "]}";
        }
        out << "\n  ],\n  \"warnings\": [";
        for (std::size_t w = 0; w < warnings.size(); ++w) out << (w ? ", " : "") << jsonText(warnings[w]);
        out << "]\n}\n";
        if (!out) throw std::runtime_error("write failed");
    } catch (const std::exception& e) {
        std::cerr << "VOXEL_SENSITIVITY\twarning\tsensitivity/index.json not written: " << e.what() << std::endl;
    }
}

} // namespace histream::voxeleb::sensitivity
