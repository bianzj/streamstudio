// ==========================================================================
// 文件：shared/imaging/ground_albedo.h
// 功能：逐像元干土短波反照率 surface.soilAlbedo（常数或静态栅格，例如 HR-GACD 裸土反照率底图）的分档光谱表。
// 口径：底图只定明暗，不改波谱形状和水分关系——
//   普通土壤：按档反推 BSM 亮度（干土谱与亮度成正比），再由 BSM 给连续波谱和随含水量的变化；
//   有给定波谱的土壤地类（如沙漠 16）：给定波谱整体乘一个系数，不随含水量变化；
//   冰雪、水体、不透水面不用；没给、NaN 或越界的像元 level = -1，沿用原来的光谱。
// 关系：image.cpp 建表；能量平衡（pixeleb.cpp）与光学成像 / 反演 / 同化查同一张表，保证同一套土壤反射率。
// ==========================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <map>
#include <vector>

namespace stream {

constexpr double kGroundAlbedoMin = 0.02, kGroundAlbedoMax = 0.80, kGroundAlbedoStep = 0.005;
constexpr int kGroundAlbedoLevels = 157;  // (0.80 − 0.02) / 0.005 + 1

// 栅格和常数进入图像管线后都存为 float。按同一精度判闭区间，避免
// 0.02f 和 0.80f 提升为 double 后越界，导致 RT 和 EB 悄悄撤销覆盖。
inline int groundAlbedoLevel(float albedo)
{
    if (!std::isfinite(albedo) || albedo < static_cast<float>(kGroundAlbedoMin) ||
        albedo > static_cast<float>(kGroundAlbedoMax)) return -1;
    return static_cast<int>(std::lround((albedo - kGroundAlbedoMin) / kGroundAlbedoStep));
}
// 将量化级号还原成干土短波反照率。
inline double groundAlbedoOfLevel(int level) { return kGroundAlbedoMin + kGroundAlbedoStep * level; }

struct GroundAlbedoTables {
    std::vector<int> level;  // [像元]；空 = 没给 soilAlbedo
    // BSM 土壤：[档][含水量步]，没用到的为空；Bins 为能量平衡的太阳分箱，Bands 为光学波段。
    std::vector<std::vector<std::vector<float>>> soilBins;
    std::vector<std::vector<std::vector<double>>> soilBands;
    // 有给定波谱的土壤地类：地类码 → [档]，没用到的为空。
    std::map<int, std::vector<std::vector<float>>> classBins;
    std::map<int, std::vector<std::vector<double>>> classBands;

    // 读取像元反照率级号，越界时以负值表示没有覆盖。
    int levelAt(std::size_t pixel) const { return pixel < level.size() ? level[pixel] : -1; }

    // 该像元 BSM 土壤的 [含水量步] 表；没有时返回 nullptr（调用方用全场景共用的表）。
    const std::vector<std::vector<float>>* soilBinTable(std::size_t pixel) const { return table(soilBins, pixel); }
    // 查询该反照率级的土壤分波段表，缺失时交给场景默认表。
    const std::vector<std::vector<double>>* soilBandTable(std::size_t pixel) const { return table(soilBands, pixel); }
    // 该像元给定波谱地类缩放后的光谱；没有时返回 nullptr（调用方用地类原光谱）。
    const std::vector<float>* classBinValues(std::size_t pixel, int code) const { return values(classBins, pixel, code); }
    // 按地类码与像元级号取得缩放后的波段值。
    const std::vector<double>* classBandValues(std::size_t pixel, int code) const { return values(classBands, pixel, code); }

private:
    // 检查量化级范围和表内容，仅借出已构建的非空表。
    template <class T>
    const std::vector<std::vector<T>>* table(const std::vector<std::vector<std::vector<T>>>& all, std::size_t pixel) const
    {
        const int l = levelAt(pixel);
        return l >= 0 && l < static_cast<int>(all.size()) && !all[l].empty() ? &all[l] : nullptr;
    }
    // 先按地类码定位，再按级号取光谱；找不到时返回空指针。
    template <class T>
    const std::vector<T>* values(const std::map<int, std::vector<std::vector<T>>>& all, std::size_t pixel, int code) const
    {
        const int l = levelAt(pixel);
        if (l < 0) return nullptr;
        const auto found = all.find(code);
        return found != all.end() && l < static_cast<int>(found->second.size()) && !found->second[l].empty() ? &found->second[l] : nullptr;
    }
};

}  // namespace stream
