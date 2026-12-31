// ==========================================================================
// 文件：classes.h
// 功能：地类参数表的数据结构与加载接口（实现见 classes.cpp，数据文件为 classes/classes.json）。
// 主要模块：
//   1. SurfaceKind / GroundKind：地表类别（缺失、植被、水体、填充）与地面类别（土壤、平面）
//   2. ClassParameters：单个地类的冠层、叶片光学、光合、地面、冰雪标记
//   3. ClassTable：256 个地类码的参数数组 + 土壤光学、缺省土壤水分、空气动力学、大气常数
//   4. loadClassTable：从 JSON 文件读入 ClassTable
// 关系：app/image.cpp 用 ClassTable::find 按像元地类码取参数；结构体类型来自 physics/types.h、physics/energy.h。
// 约定：地类码 0–255；表中未定义的码 find() 返回 nullptr；填充值 18 与 255 一律视为填充（见 docs/stream-porting.md）。
// ==========================================================================

#pragma once
#include "../../pixeleb/energy.h"
#include "physics/structured_canopy.h"
#include "physics/types.h"
#include "urban_spec.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

class CPLJSONObject;

namespace stream {

// SurfaceKind：Missing = 表中未定义；Vegetation = 植被/裸地/城市等需要求能量平衡的类；
// Water = 水体（不求能量平衡，光学按水体光谱成像）；Fill = 填充值。
// GroundKind：Soil = 土壤（含 BSM 光谱、Hapke 与含水量发射率）；Flat = 非土壤地面。
// GroundSurfaceKind：细化非土壤地表的光学光谱类型（Water/Snow/Impervious/Flat），供多/高光谱全谱建模。
enum class SurfaceKind { Missing, Vegetation, Water, Fill };
enum class GroundKind { Soil, Flat };
enum class GroundSurfaceKind { Soil, Water, Snow, Impervious, Flat };

// 结构体：单个地类的全部参数（冠层、叶片 PROSPECT-D、光合、地面、气孔/阻抗等），由 loadClassTable 填充。
// groundReflectance 为非土壤地面的宽带/回退反射率；groundSpectrum 为可选自定义 (波长 nm/μm, 反射率) 控制点；
// ice = true 时该类地面温度上限为 273.15 K（融化热汇），不限制叶温。
struct ClassParameters {
    SurfaceKind surface = SurfaceKind::Missing;
    std::string name;
    Canopy canopy;
    LeafOptics leaf;
    Photosynthesis photosynthesis;
    GroundKind groundKind = GroundKind::Soil;
    GroundSurfaceKind groundSurfaceKind = GroundSurfaceKind::Soil;
    float groundReflectance = 0.15f;  // flat / reference spectral reflectance of a non-soil ground
    std::filesystem::path groundSpectrumFile;
    std::vector<std::pair<double, double>> groundSpectrumPoints;
    Ground ground;
    // 2026-12-26：该地类的 ground 块自己给了热参数（conductivity / volumetricCapacity / thermalInertia）或 surfaceResistance。
    // 土壤类地面（如沙漠 16）给了就直接用，不按含水量计算，也不被运行配置的 energy.soil* 覆盖（那些键只管其他土壤）。
    bool groundThermalGiven = false;
    bool groundResistanceGiven = false;
    // 正值：未冻结湿地使用饱和含水量下限和此土壤边界层阻抗（s/m）；0：普通地面。
    double warmWetlandBoundaryResistance = 0.0;
    bool ice = false;  // ground.surface is snow / ice / glacier: ground temperatures are capped at 273.15 K (energy.iceMelt)
    // 2026-12-06（TiRT 移植 T1）：冠层结构——均质（缺省）、垄行或离散树冠。平地像元的光学与热红外成像按该结构计算
    // （physics/structured_canopy）；能量平衡、反演与同化仍按均质冠层。来源见 parseCanopyStructure。
    // Canopy structure of the class: homogeneous (default), rows or crowns. Used by the optical and thermal imaging of
    // flat pixels; the energy balance, retrievals and assimilation still treat every canopy as homogeneous.
    CanopyStructure structure;
    // 结构键存在但参数不可用时的原因（空 = 没有问题）；该地类按均质冠层处理，image.cpp 给出警告。
    std::string structureProblem;
    // FIX(2026-11-21 C9): crown / row structure keys found in classes.json for this class (comma separated, empty =
    // none) that could NOT be turned into a usable structure (2026-12-06: usable ones are in `structure`).
    std::string ignoredStructure;
    // 2026-12-06（单一参考原则）：该地类的结构条目里还写着已取消的 "closure" 键（闭合级别只有 standard）。
    // 键被忽略，image.cpp 对用到的地类写一条 warning。
    bool retiredClosureKey = false;
    // 2026-12-06（TiRT 移植 T4）：城市参数（classes.json 的 "urban"）。enabled 为真时该地类按城市模型成像
    // （physics/urban）；缺省不启用，结果与以前相同。urbanProblem 为参数不可用的原因。
    UrbanSpec urban;
    std::string urbanProblem;
};

// 作用：解析一组冠层结构参数（地类表与运行配置共用）。typeHint 为省略 "type" 时的类型（"row" / "crown" / ""）。
//   垄行：width 行宽、blank 行间空白（或 spacing 行距 = 行宽 + 行间）、height 行高（m）、azimuth 走向（度，自北顺时针，缺省 0）。
//   树冠：density 株密度（株 m-2）、radius 水平半径、halfHeight 垂直半轴（或 crownHeight 冠高 = 2 × 垂直半轴）、
//         baseHeight 冠底高（m，缺省取垂直半轴）；也接受旧的三元组 treeStand、canopyHeight（冠高）、crownShape（冠高 / 冠径）。
// 返回：true = structure 已填好且可用；false = 参数缺失或越界，problem 给出原因（调用方按均质冠层继续，不抛异常）。
// "type": "homogeneous" 返回 true 并给出均质结构。
bool parseCanopyStructure(const CPLJSONObject& object, const std::string& typeHint, CanopyStructure& structure,
                          std::string& problem);

// 结构体：地类参数表。classes 按地类码索引；soilOptics 为 BSM 参数；defaultSoilMoisture 为缺省土壤含水量；
// aerodynamics 为空气动力学系数；大气参数包括参考高度 referenceHeight（m）、co2（ppm，即 μmol/mol）与 o2（mmol/mol）。
struct ClassTable {
    std::array<ClassParameters, 256> classes;
    SoilOptics soilOptics;
    float defaultSoilMoisture = 0.25f;
    Aerodynamics aerodynamics;
    double referenceHeight = 15.0, co2 = 380.0, o2 = 209.0;  // 2026-12-08：referenceHeight 回退 10 → 15，与 classes.json、config 一致

    const ClassParameters* find(float code) const;
};

ClassTable loadClassTable(const std::filesystem::path& file);

// 2026-12-08：用户地类参数（工程或运行配置的 classTable）。地类参数写在引擎外，改参数不必改引擎。
//   file：一个地类参数文件（kind 可省略），可以是完整的表，也可以只写要改的地类与字段；
//   entries：同样格式的地类条目数组（JSON 文本），在 file 之后应用。
// 合并规则：按地类码把条目与内置表（stream-defined/classes.json）深度合并——对象逐键合并，数值 / 字符串 / 数组整项替换；
// 表里没有的地类码作为新地类加入；文件顶层的 soil / atmosphere / aerodynamics 同样深度合并。
struct ClassTableOverlay {
    std::filesystem::path file;
    std::string entries;  // JSON array text; empty = none
    // 只有覆盖文件和内联地类数组均为空时才跳过合并。
    bool empty() const { return file.empty() && entries.empty(); }
};

// 作用：读内置表并应用用户地类参数。健壮优先：文件读不了、条目格式不对、某个地类合并后参数越界时，
// 只跳过这一处并在 warnings 里说明，其余照常应用；applied 列出实际生效的条目（如 "file:classes[12]"）。
ClassTable loadClassTable(const std::filesystem::path& file, const ClassTableOverlay& overlay,
                          std::vector<std::string>& warnings, std::vector<std::string>& applied);

}  // namespace stream
