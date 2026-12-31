#pragma once

// ==========================================================================
// 文件：surface_raster.h
// 功能：2026-12-15：体元引擎（VoxelRT / VoxelEB，GPU 与原生 CPU）的“三维栅格参数”共用读取：用一张俯视栅格给每个
//   地面列 (x,z) 赋值，支持土壤水分、冠层结构、叶片光学和组分温度。重采样、nodata 回落、时间插值、
//   LAI → 逐体元 LAD 都只在这里实现一次，所有后端调用同一组函数。
// 工程键（configuration.scene，取值结构与像元引擎 PixelEB 的 surface.* 相同：{file, band} 或 {value}，
//   另可写 source = "constant" | "raster" 显式选择；times 与 resample 为本模块新增的可选项）：
//   soilMoisture      土壤体积含水量 m³/m³（PixelEB surface.soilMoisture）
//   lai               叶面积指数 m²/m²（PixelEB surface.lai）
//   vegetationHeight  冠层顶高度 m（地面以上；PixelEB surface.vegetationHeight）
//   vegetationBase    冠层底高度 m（地面以上，缺省 0；本模块新增）
//   ladFile           兼容入口：直接给逐列 LAD（m²/m³）的栅格（旧 background.ladfile），整列同一密度
//   2026-12-16 逐列叶片 PROSPECT-D 参数（只 VoxelRT 使用；键名、单位、有效范围同 PixelEB surface.*）：
//   cab               叶绿素 μg cm⁻²，[0, 150]
//   car（别名 cca）   类胡萝卜素 μg cm⁻²，[0, 60]
//   anth（别名 cant） 花青素 μg cm⁻²，[0, 30]
//   cw                等效水厚 cm，[1e-5, 0.1]
//   cdm               干物质 g cm⁻²，[1e-5, 0.1]
//   leafN             叶结构参数 N，[1, 4]
//     作用对象：湍流植被体元（同 LAI），且该体元网格光谱为 Prospect 模型；给出的参数按列取值并量化（Cab 0.5、Car 0.25、
//     Anth 0.05、Cw 0.0005、Cdm 0.0002、N 0.01），未给出或该列 nodata 的参数取网格光谱自己的值，去重后生成光谱变体行
//     （VoxelRT host_scene.cpp）。VoxelEB 暂不支持，给了只 warning 并忽略。
//   2026-12-16 逐列组分温度（只 VoxelRT；组分名同 PixelEB temperature.components）：
//   componentTemperatures = {soilSunlit, soilShaded, leafSunlit, leafShaded}，每个子键同上取值结构，K，有效 [150, 400]。
//     背景土壤体元（meshId 0 且 SOIL）用 soil*，湍流植被体元用 leaf*，覆盖材质 thermals 的向阳 / 背阴温度（GPU 着色器
//     voxelTemperature、原生 CPU materialOf 按向阳比例混合，规则不变）；缺失 / nodata / 越界的组分回落到材质值并 warning。
//     VoxelEB 的温度来自能量平衡，不支持，给了只 warning 并忽略。
//   每个量：{source, value, file, band(缺省 1), times?, resample?("bilinear" 缺省 | "nearest")}
// 栅格到地面列的对应（列下标 = x + z·nx，与着色器 SurfFlatten 相同）：
//   A) 栅格带地理参考、场景 DEM 也带地理参考：列中心按 DEM 在场景中的实际摆放位置（scene.cpp demHeightAboveMinimum：
//      场景 x → DEM 行（翻转），场景 z → DEM 列）换到 DEM 地图坐标，再按栅格自身地理参考取值（坐标系不同时用 OGR 转换），
//      保证与地形逐列对齐。
//   B) 其余情形（平地、无地理参考）：整幅覆盖场景，俯视北上：影像列 ↔ x（东），影像第 0 行 ↔ 最大 z（北），
//      与逐柱产品 soil_water_T=*.tif、本模块的 surface_rasters.tif 同一方向（产品可原样作输入）。尺寸与列网格相同时
//      一一对应；不同则按比例最近邻并写 warning。旧 LAD 路径（surfio->lads，行 = z 不翻转）从未接通，不沿用其方向。
// 回落：文件读不了、波段不存在、尺寸为 0、值超出有效范围、nodata / 非有限值 → 该列用调用方给的原值（材质、地形经验场、
//   冠层参数密度），并写 warning，不中止。
// 时间维：给 times（与气象节点 t 同一格式：年积日小数）且波段数够时，第 band.. band+n-1 波段依次对应 times，按节点
//   时刻线性插值（区间外取端值）；不给只用 band。
// ==========================================================================

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

struct Background;
struct VoxelLink;
struct InstanceLink;
struct MeshLink;
struct Canopy;
struct SoilSet;

namespace histream::surface_raster {

// 一个栅格参数（工程键的解析结果）。
struct Field {
    std::string key;
    bool present{false};
    bool fromFile{false};
    double value{std::numeric_limits<double>::quiet_NaN()};
    std::string file;
    int band{1};
    std::vector<double> times;
    bool bilinear{true};
};

struct Settings {
    Field soilMoisture, lai, vegetationHeight, vegetationBase, lad;
    // 2026-12-16：lai.profile —— 列内 LAI 的垂直分配。0 uniform（缺省，原行为）：[base, top] 上均匀；1 scale：保留体元已有的
    //   叶面积密度分布（leafDensity > 0 用它，== 0 用冠层 density），整列乘一个因子使列 LAI = 目标；2 beta：相对高度
    //   t ∈ [0, 1] 上按 Beta(profileA, profileB) 分配（体元权重 = 该体元区间上的 Beta CDF 之差）。
    int laiProfile{0};
    double profileA{2.0}, profileB{2.0};
    // 2026-12-16：逐列叶片 PROSPECT-D 参数（只 VoxelRT）。
    Field cab, car, anth, cw, cdm, leafN;
    // 2026-12-16：逐列组分温度 K（componentTemperatures.{soilSunlit, soilShaded, leafSunlit, leafShaded}，只 VoxelRT）。
    Field soilSunlit, soilShaded, leafSunlit, leafShaded;
    // 判断配置中是否指定了土壤含水量。
    bool soil() const { return soilMoisture.present; }
    // 判断是否给出了 LAI 或直接给出了 LAD。
    bool vegetation() const { return lai.present || lad.present; }
    // 判断六个叶片参数中是否至少配置了一个。
    bool leaf() const { return cab.present || car.present || anth.present || cw.present || cdm.present || leafN.present; }
    // 判断四个日照或阴影组分温度中是否有配置项。
    bool temperature() const { return soilSunlit.present || soilShaded.present || leafSunlit.present || leafShaded.present; }
    // 汇总配置存在性，不代表对应栅格已成功载入。
    bool any() const { return soil() || vegetation() || leaf() || temperature(); }
};

// 解析 SceneXml::surfaceRastersJson（fileio_json.cpp 写入，文件路径已解析为绝对路径）。键写错只 warning。
Settings parseSettings(const std::string& json, std::vector<std::string>& warnings);

// 地面列网格（与体元网格的 x、z 两轴相同）。
struct ColumnGrid {
    int nx{0}, nz{0};
    double spacing{1.0};
    double sceneX{0.0}, sceneY{0.0};  // 场景水平尺寸（m）
    std::string demFile;              // 有 DEM 地形时为 DEM 文件（场景的地理参考来源），否则空
    // 计算水平列总数，任一维非正时按空网格处理。
    std::size_t size() const { return std::size_t(nx > 0 ? nx : 0) * std::size_t(nz > 0 ? nz : 0); }
    // 按 X 连续、Z 换行的顺序将水平坐标展平。
    std::size_t column(int x, int z) const { return std::size_t(x) + std::size_t(z) * std::size_t(nx); }
    // 在生成无符号索引前排除负坐标及越界格点。
    bool inside(int x, int z) const { return x >= 0 && z >= 0 && x < nx && z < nz; }
};
ColumnGrid columnGrid(const Background& background, int nx, int nz, float spacing);

// 已映射到地面列的栅格：每个时间层一幅 nx·nz（列下标 x + z·nx），NaN = 该列无有效值（回落）。
struct ColumnRaster {
    std::vector<std::vector<float>> layers;
    std::vector<double> times;  // 与 layers 同长；空表示不随时间
    // 按是否有数据层判定栅格存在，不检查每列的有效性。
    bool valid() const { return !layers.empty(); }
    // 只有多个数据层时才需要按时间取值。
    bool timeVarying() const { return layers.size() > 1; }
};

// 读入并映射到列网格。值不在 [minimum, maximum] 内的像元视为无效（计数写 warning）。读不了返回空（valid() 为假）。
ColumnRaster loadField(const Field& field, const ColumnGrid& grid, const std::string& label, double minimum, double maximum,
                       std::vector<std::string>& warnings);

// 唯一的取值函数：time 处（NaN = 第一层）该列的值，时间线性插值，无效时返回 fallback。
float columnValue(const ColumnRaster& raster, std::size_t column, double time, float fallback);

// 2026-12-15：逐体元叶面积密度的约定（VoxelLink.leafDensity）：> 0 为该体元的 LAD；== 0 用冠层参数 density（原行为）；
//   < 0 表示该体元明确无叶（LAI 栅格的冠层高度范围之外），密度为 0。着色器 functions.glsl ResolveTurbidDensity 同一规则。
inline float resolvedLeafDensity(float voxelDensity, float canopyDensity)
{
    if (voxelDensity > 0.0f) return voxelDensity;
    if (voxelDensity < 0.0f) return 0.0f;
    return canopyDensity > 0.0f ? canopyDensity : 0.0f;
}

// 2026-12-16：逐列叶片 PROSPECT-D 参数（cab, car, anth, cw, cdm, leafN 的顺序）：有效范围（同 PixelEB image.cpp）与量化步长。
inline constexpr int kLeafParameterCount = 6;
inline constexpr const char* kLeafKeys[kLeafParameterCount] = {"cab", "car", "anth", "cw", "cdm", "leafN"};
inline constexpr double kLeafMinimum[kLeafParameterCount] = {0.0, 0.0, 0.0, 1e-5, 1e-5, 1.0};
inline constexpr double kLeafMaximum[kLeafParameterCount] = {150.0, 60.0, 30.0, 0.1, 0.1, 4.0};
inline constexpr double kLeafStep[kLeafParameterCount] = {0.5, 0.25, 0.05, 0.0005, 0.0002, 0.01};

// 一个地面列的叶片参数（顺序同 kLeafKeys），NaN = 未给或 nodata（取网格光谱自己的值）。
struct LeafColumn {
    float values[kLeafParameterCount];
    bool any() const;
};

// 场景内的三维栅格参数（每次运行一个，各后端共用）。
class SceneRasters {
public:
    // 没有配置任何键时返回空指针（原行为，逐位不变）。engine 不是 "VoxelRT" 时逐列叶片参数只 warning 并忽略。
    static std::shared_ptr<SceneRasters> create(const std::string& json, const Background& background, int nx, int nz,
                                                float spacing, const std::string& engine);

    // 只读访问解析后的字段配置。
    const Settings& settings() const { return m_settings; }
    // 读取各栅格共用的列网格，避免重复构造坐标。
    const ColumnGrid& grid() const { return m_grid; }
    // 判断已加载的土壤水分栅格是否可用。
    bool soil() const { return m_soil.valid(); }
    // 判断土壤水分覆盖值是否随时间更新。
    bool soilTimeVarying() const { return m_soil.timeVarying(); }
    // 返回载入时记录的土壤水分上限值。
    float soilMaximum() const { return m_soilMaximum; }
    // 检查是否已载入有效的 LAI 或 LAD 数据。
    bool vegetation() const { return m_lai.valid() || m_lad.valid(); }
    // 2026-12-16：逐列叶片参数（至少一个键读入成功）。
    bool leaf() const;
    LeafColumn leafColumn(std::size_t column, double time) const;
    // 调用方（VoxelRT）记录叶片光谱变体的结果，写进诊断。
    void recordLeaf(std::size_t voxels, std::size_t variantVoxels, std::size_t variants, std::size_t fallbackVoxels);

    // 2026-12-16：逐列组分温度（至少一个子键读入成功）。返回逐体元覆盖值（每体元 2 个：向阳、背阴 K，下标 2i、2i+1；
    //   -1 = 用材质 thermals）：背景土壤体元（meshId 0 且类型 SOIL）取 soilSunlit / soilShaded，湍流植被体元（判据同
    //   applyVegetation）取 leafSunlit / leafShaded；该列该组分无效时为 -1。其余体元全为 -1。
    bool temperature() const;
    std::vector<float> componentTemperatures(double time, const std::vector<VoxelLink>& links,
                                             const std::vector<InstanceLink>& instances, const std::vector<MeshLink>& meshes,
                                             const std::vector<Canopy>& canopies);

    // 植被：在 time 时刻（NaN = 第一层）按列 LAI 与冠层高度写逐体元 leafDensity（见 resolvedLeafDensity）。
    //   列内 LAD = LAI / (height − base)，体元按与 [base, height] 的重叠比例取值（体元比冠层厚或薄时列 LAI 仍等于输入）。
    //   作用对象：湍流植被体元（Type::VEGETATION、冠层 structureType 0、无 HEX 介质）。没有这类体元时 warning 说明未使用。
    void applyVegetation(double time, float stepHeight, std::vector<VoxelLink>& links, const std::vector<InstanceLink>& instances,
                         const std::vector<MeshLink>& meshes, const std::vector<Canopy>& canopies);

    // 土壤：逐体元（背景土壤体元：meshId 0 且类型 SOIL）的栅格含水量，其余与无效列为 -1（调用方保留原值）。
    //   soils 非空时以材质 SatWater 为上限（与着色器 localSaturatedMoisture 一样限至 [0, 1] m³/m³），
    //   VoxelEB 的 GPU 与原生 CPU 都传 soilsets。
    std::vector<float> soilMoisture(double time, const std::vector<VoxelLink>& links, const std::vector<InstanceLink>& instances,
                                    const std::vector<MeshLink>& meshes, const std::vector<SoilSet>* soils = nullptr) const;

    // 诊断：output/surface_rasters.tif（俯视北上，与 soil_water_T 同一方向）与 diagnostics/surface_rasters.json。
    //   voxelSoil：实际作用到体元的含水量（-1 处写 fallbackSoil）。写失败只 warning。
    void writeProducts(const std::string& outputDir, double time, const std::vector<float>* voxelSoil, float fallbackSoil,
                       const std::vector<VoxelLink>& links, const std::vector<InstanceLink>& instances,
                       const std::vector<MeshLink>& meshes, const std::string& backend) const;

    void warn(const std::string& text);
    // 只读访问载入与应用逐列参数期间累计的告警。
    const std::vector<std::string>& warnings() const { return m_warnings; }

private:
    Settings m_settings;
    ColumnGrid m_grid;
    ColumnRaster m_soil, m_lai, m_height, m_base, m_lad;
    ColumnRaster m_leaf[kLeafParameterCount];  // 2026-12-16：顺序同 kLeafKeys
    std::size_t m_leafVoxels{}, m_leafVariantVoxels{}, m_leafVariants{}, m_leafFallbackVoxels{};
    bool m_leafRecorded{false};
    // 2026-12-16：组分温度（soilSunlit, soilShaded, leafSunlit, leafShaded 的顺序）与作用统计。
    ColumnRaster m_temperature[4];
    std::size_t m_temperatureSoilVoxels{}, m_temperatureLeafVoxels{};
    bool m_temperatureRecorded{false};
    float m_soilMaximum{1.0f};
    std::string m_engine;
    std::vector<std::string> m_warnings;
    // applyVegetation 的逐列结果（诊断）。
    std::vector<float> m_laiInput, m_laiApplied, m_heightUsed, m_baseUsed;
    std::size_t m_vegetationVoxels{}, m_emptyVoxels{}, m_laiColumns{}, m_missingColumns{}, m_shortColumns{};
    // 2026-12-16：lai.profile 的诊断（非 uniform 时：原有列 LAI、LAD 重心高度前 / 后）与计数。
    std::vector<float> m_laiOriginal, m_centroidBefore, m_centroidAfter;
    std::size_t m_hexVoxelsSkipped{}, m_scaledColumns{}, m_scaleFallbackColumns{};
    // 2026-12-17：Beta CDF 连分式到迭代上限仍未收敛的次数（lai.profile = beta）；只有 HEX 植被体元的列数（不计入 missingColumns）。
    std::size_t m_betaUnconverged{}, m_hexOnlyColumns{};
};

// 节点 node 的气象时刻（年积日小数，与 times 同一格式）；没有该节点时为 NaN（取第一层）。
template<class IO>
double nodeTime(const IO& scene, int node)
{
    if (node < 0 || std::size_t(node) >= scene.meteos.size()) return std::numeric_limits<double>::quiet_NaN();
    return double(scene.meteos[std::size_t(node)].t);
}

// 体元 IO（VoxelebIO / VoxelrtIO）通用入口：场景体元化之后调用一次。建立 SceneRasters 并写植被 LAD。
template<class IO>
std::shared_ptr<SceneRasters> prepare(const std::string& json, const Background& background, IO& scene, double time,
                                      const std::string& engine)
{
    auto rasters = SceneRasters::create(json, background, scene.voxelSize_XZY.x, scene.voxelSize_XZY.z, scene.stepsize_surface,
                                        engine);
    if (rasters && rasters->vegetation())
        rasters->applyVegetation(time, scene.stepsize_height, scene.m_voxelio->voxellinks, scene.m_instanceio->instanceLinks,
                                 scene.m_meshio->meshLinks, scene.m_meshio->canopies);
    return rasters;
}

} // namespace histream::surface_raster
