// ==========================================================================
// 文件：terrain_cones.h
// 功能：TiRT 的统计锥复合地形（terrain_type = 2：锥高、锥底半径、锥密度描述的 Poisson 锥群 + 平地背景），
//       锥面与平地上可有均质 / 垄行 / 树冠冠层（TiRT 移植 T3b，2026-12-06）。
// 主要接口：
//   1. ConeTerrain：锥群几何（可多类锥），缓存只与锥形有关的量（半球积分、锥面受光份额的方向积分）
//   2. coneScatterTerms：terrain_exchange.TerrainExchange.scatter_terms（面元—面元、面元—平地的一次交换几何）
//   3. coneThermalWeights：terrain_forest.TerrainForest 的四组分有效发射率（直接项 + 冠层散射 + 地形交换，能量预算截断）
//   4. coneReflectance：optical_terrain_standard.reflectance（一次散射 + 各部分冠层节点辐射度 + 地形一次交换）
//   5. ConeEnergyGeometry / coneEnergyGeometry：terrain_energy._geometry 的复合分支（12 个锥面方位 + 平地，面积、
//      直射分配、天空视角、互易交换因子），能量平衡的短波 / 长波按面元合成（实现在 pixeleb/cone_energy.*）
// 约定：角度为度；冠层参数沿用 CanopyStructure（standard 闭合）；锥面上的冠层按面元面积折算
//       （LAI 与树冠密度乘 cos β）；只有 double 版本。参考值见 tests/stream/data/tirt_parity_t3b.txt。
//       2026-12-12 起热红外权重、反射率与地形交换项的实现在单源核 shader/stream/pixel_cones.h（GPU 同一份），
//       锥类上限 16（超过时 ConeTerrain 无效并给出原因，调用方按平地降级）。
// ==========================================================================

#pragma once
#include "structured_canopy.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace stream {

struct ConeShape { double height = 20.0, radius = 10.0, density = 0.001; };

// 冠层：结构（均质 / 垄行 / 树冠）、LAI、热点；rowTable 可选（垄行半球间隙查找表）。
struct ConeCanopy {
    CanopyStructure structure;
    double lai = 0.0, hotspot = 0.2;
    const RowHemisphere* rowTable = nullptr;
};

class ConeTerrain {
public:
    explicit ConeTerrain(std::vector<ConeShape> shapes);
    // 查询锥群参数是否通过构造阶段校验。
    bool valid() const { return valid_; }
    // 读取几何无效时记录的降级原因。
    const std::string& problem() const { return problem_; }
    // 按输入顺序借出用于构建地形的锥形列表。
    const std::vector<ConeShape>& shapes() const { return shapes_; }
    // 返回各锥底在水平面上的合计占地比例。
    double occupied() const { return occupied_; }
    // 检查所有锥密度是否为零，以便转用平面闭合。
    bool flat() const { return flat_; }  // every density is 0: plane closure

    // 与锥形有关、与方向无关的缓存量。
    struct Hemisphere { std::vector<std::array<double, 3>> up, down; };  // per shape, n_part = 3
    // 访问各类锥体上下半球的积分缓存。
    const Hemisphere& hemisphere() const { return hemisphere_; }
    struct Share {
        std::vector<std::array<double, 3>> normals;  // 10 facets per shape
        std::vector<double> area;
        std::vector<std::vector<double>> seenNorm;   // [direction][facet]
        std::vector<std::vector<double>> recvView;   // [direction][facet]
        std::vector<double> groundWeight;            // [direction]
        std::vector<std::vector<double>> facetWeight;  // [shape][direction]
    };
    // 借出共享几何权重和法线，避免按观测方向重新建表。
    const Share& share() const { return share_; }
    // 单源核的锥群表（pixel_kernels.h packConeTerrain，C++ 布局）：构造时打包一次，各线程只读。
    const std::vector<double>& kernelTable() const { return kernel_; }

private:
    void packKernel();
    std::vector<ConeShape> shapes_;
    bool valid_ = false, flat_ = false;
    std::string problem_;
    double occupied_ = 0.0;
    Hemisphere hemisphere_;
    Share share_;
    std::vector<double> kernel_;
};

struct ConeScatterTerms {
    double i0v = 0, eu = 0, ed = 0, p = 0, ws = 0, occupied = 0, planeView = 0, groundSunlit = 0, sww = 0, sws = 0;
};
ConeScatterTerms coneScatterTerms(const ConeTerrain& terrain, double vza, double vaa, double sza, double saa);

// 四组分有效发射率权重 [土壤光照, 土壤阴影, 叶片光照, 叶片阴影]（黑天空）。观测天顶角按 TiRT 限到 [1e-3, 89.999]，
// 天底时观测方位取太阳方位；sza 须小于 90（调用方在夜间把光照并入阴影）。
std::array<double, 4> coneThermalWeights(const ConeTerrain& terrain, const ConeCanopy& canopy, double leafEmissivity,
                                         double soilEmissivity, double vza, double vaa, double sza, double saa);

// 方向反射率（水平面辐照为参照）。sunlit 为假时没有直射。
double coneReflectance(const ConeTerrain& terrain, const ConeCanopy& canopy, double leafReflectance,
                       double leafTransmittance, double soilReflectance, double vza, double vaa, double sza, double saa,
                       double diffuseFraction, bool sunlit);

// terrain_energy._geometry（复合分支，单一锥类）：13 个面元群（平地 + 12 个锥面方位）。
struct ConeEnergyGeometry {
    bool compound = false;
    int count = 1;
    double area[13]{}, slope[13]{}, aspect[13]{}, localZenith[13]{}, localAzimuth[13]{};
    double visibility[13]{}, direct[13]{}, sky[13]{};
    double factors[13][13]{};
};
ConeEnergyGeometry coneEnergyGeometry(const ConeShape& shape, double sza, double saa);

}  // namespace stream
