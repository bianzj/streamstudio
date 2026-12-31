// VoxelEB 逐列水量接口：在能量迭代前后各交换一次水热反馈，并向 CPU 断点提供持久状态。

#pragma once

// 2026-12-15：逐体元土壤水柱（VoxelEB）。每个地面土壤体元柱 (x,z) 一根三层水柱，逐节点更新；
//   原生 CPU（cpu_canopy_run.h、cpu_voxeleb.cpp runCpuSoilScene）与 GPU（voxeleb.cpp）两个后端共用本模块。
//   水柱物理只在 cpu_water_column.h（beginWaterColumn / finishWaterColumn），本模块只做：柱划分、逐柱驱动、
//   列间侧向汇流、冠层截留水桶、逐体元反馈（rss、热性质、蒸发上限、根系胁迫、蒸腾上限、土壤光谱行）、
//   全场汇总诊断与逐柱产品。
// 约定：
//   - 柱：每个有效的土壤体元（mesh.type == SOIL；背景 meshId 0 在背景为土壤时即为 SOIL）以 (x,z) 为键；同一 (x,z)
//     的多个土壤体元（如 DEM 台阶侧面）共用一根柱，各自的土面蒸发都计入该柱。非土壤背景（水体/建筑）没有土壤水，不建柱。
//   - 叶片体元按 (x,z) 归到正下方的柱，找不到时归最近的柱（水平距离平方最小，并列取先建的柱）。
//   - 每柱面积相同（一个体元水平足迹），全场汇总为柱的算术平均即面积加权平均。
//   - 降雨、灌溉全场均匀。方法选项（cpu_water_input.h WaterMethodOptions）：
//       lateralFlow  none | routing（缺省）：列间侧向汇流，见 voxel_water_field.cpp 的“侧向汇流”说明；
//       interception none | bucket（缺省）：冠层截留水桶，容量 = interceptionPerLai × 该列 LAI；
//       soilSpectrum field-mean | per-column（缺省）：BSM 土壤光谱按全场平均 / 按该列表层含水量的量化变体。
//       2026-12-15 第三批：ponding fill-spill（缺省）| none、boundary open（缺省）| closed、infiltration green-ampt（缺省）|
//       constant、wetCanopy deardorff（缺省）| none，见 voxel_water_field.cpp 的“积水与洼地蓄水”“湿叶”说明。
//       2026-12-15 第四批：overlandFlow kinematic（缺省）| instant（地表漫流，见 .cpp“地表漫流”）；
//       percolation campbell（缺省）| capped（层间下渗，见 cpu_water_column.h）。
#include "cpu_water_node.h"

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace histream::voxeleb {

// 2026-12-15：节点末某体元的能量平衡结果（各后端从自己的状态里取出，同一含义）。
// LE 为单面通量（叶片两面由 PlotWaterFlux 乘 2），GPP 为单位叶面积。
struct VoxelWaterSample {
    float sunlitK{}, shadedK{}, solar{}, latentSunlit{}, latentShaded{}, grossSunlit{}, grossShaded{};
    bool rejected{};
    float wetSunlit{}, wetShaded{};  // 2026-12-15：LE 中湿叶蒸发部分（每单面，wetCanopy = deardorff；其余 0）
};

class VoxelWaterField {
public:
    // prescribedSurface（可空）：逐体元预设表层含水量（GPU 地形经验场 voxelAirs.soilMoisture，<0 表示无）。
    // 没有任何土壤体元时抛异常，由调用方降级为固定含水量并提示。
    VoxelWaterField(const CpuWaterInput& input, const FileIO& file, const VoxelebIO& scene, std::string backend,
                    const std::vector<float>* prescribedSurface = nullptr);

    // 返回实际参与水量计算的水平列数，而非体元总数。
    std::size_t columnCount() const { return m_columns.size(); }
    // 只读访问构造水柱时保存的配置和供水脉冲。
    const CpuWaterInput& input() const { return m_input; }

    // 节点开始（EB 迭代之外调用一次）：冠层截留 → 逐柱入渗/排水（routing 时按高程从高到低，上游地表径流作为本节点
    // 下游柱的来水）→ 逐柱蒸发上限、蒸腾可供量与根系胁迫。返回全场平均表层含水量（field-mean 光谱用）。
    double begin(int node, double stepSeconds);

    // 2026-12-15：节点开始、begin 之后调用：按 soilSpectrum 更新土壤光谱。per-column 且变体表可用时给每列指定
    //   变体行并写 scene.voxelSpectralRows；否则按全场平均改写背景光谱行（原行为）并清空 voxelSpectralRows。
    //   返回光谱表内容是否有改动（GPU 需重传光谱缓冲；CPU 需刷新派生量）。
    bool updateOptics(const FileIO& file, VoxelebIO& scene, double meanSurface,
                      water_optics::SoilSpectrumVariants* variants);
    // 反映本次是否实际使用逐列变体，而非仅检查配置请求。
    bool perColumnSpectra() const { return m_spectrumPerColumn; }

    // CPU：逐体元材质。土壤体元取本柱表层含水量的 rss / 导热 / 热容（soilAtMoisture，常数方法保持常数）、蒸发上限与
    // 本柱光谱行的热红外发射率；叶片体元取本柱根系胁迫与蒸腾上限；其余体元为 base。
    void materials(const FileIO& file, const VoxelebIO& scene, const SoilMaterial& base,
                   std::vector<SoilMaterial>& out) const;

    // GPU：逐体元反馈量（与 materials 同一含义）。
    float voxelSurface(std::size_t voxel) const;     // 土壤体元：本柱求解时刻表层含水量；其余 -1
    float voxelWaterLimit(std::size_t voxel) const;  // 土壤：蒸发上限；叶片：蒸腾上限（kg m-2 s-1，每单面）；其余 -1
    float voxelRootStress(std::size_t voxel) const;  // 叶片：本柱根系胁迫；其余 -1
    int voxelSpectralRow(std::size_t voxel) const;   // 2026-12-15：土壤体元的光谱变体行；-1 用网格光谱
    // 自由水面比例。土壤体元：fill-spill 时求解时刻积水达到 0.01 mm 为 1、否则 0；叶片：wetCanopy =
    //   deardorff 时为 fwet = (S/Smax)^(2/3)；未启用为 -1（逐位不变）。
    float voxelWetFraction(std::size_t voxel) const;
    float voxelWetLimit(std::size_t voxel) const;    // 2026-12-15：叶片湿叶部分供水上限（kg m-2 s-1，每单面）；其余 -1

    // 节点末：逐柱 finish（湿叶蒸发、土面蒸发、上方叶片蒸腾、露水）→ routing 时浅层壤中流再分配，写
    // diagnostics/water_node=<n>.json（全场汇总）与逐柱产品 soil_water_T=<时刻>.tif（俯视图）。写文件失败只警告。
    void finish(int node, const FileIO& file, const VoxelebIO& scene, double stepSeconds,
                const std::function<VoxelWaterSample(std::size_t)>& sample, bool bsmUpdated);

    // 最近一个节点求解时刻的逐体元表层含水量（与该节点温度同一时刻；非土壤 -1），交给微波 / 毫米波。
    std::vector<float> voxelSurfaceMoisture() const;

    // 断点：逐柱持久状态（每柱三个 double）与 2026-12-15 新增的冠层截留量、待入流地表水（mm）。
    std::vector<WaterColumnState>& states() { return m_state; }
    // 供断点保存读取各柱的三层体积含水量。
    const std::vector<WaterColumnState>& states() const { return m_state; }
    // 恢复断点时写入逐柱冠层截留水深（mm）。
    std::vector<double>& canopyStorage() { return m_canopy; }
    // 恢复下一节点尚待接收的逐柱地表来水（mm）。
    std::vector<double>& pendingRunOn() { return m_pending; }
    // 只读取得冠层截留库，保存时与土层水量分开记录。
    const std::vector<double>& canopyStorage() const { return m_canopy; }
    // 保存跨节点待入流量，不与当前积水合并。
    const std::vector<double>& pendingRunOn() const { return m_pending; }
    // 2026-12-15：断点 v5 新增：地表积水深（mm）与 Green–Ampt 事件累计入渗（mm）。
    std::vector<double>& pond() { return m_pond; }
    // 恢复 Green–Ampt 当前降雨事件的逐柱累计入渗量。
    std::vector<double>& cumulativeInfiltration() { return m_cumulative; }
    // 只读取得节点末积水深度，包含仍在漫流的水量。
    const std::vector<double>& pond() const { return m_pond; }
    // 只读取得累计入渗量，供续算保留湿润锋历史。
    const std::vector<double>& cumulativeInfiltration() const { return m_cumulative; }

private:
    struct Column {
        int x{}, z{};
        int soilFaces{};
        double leafArea{}; // 上方叶面积指数（单位柱面积的叶面积）
        int bioId{};
        std::size_t firstVoxel{};
        double elevation{}; // 2026-12-15：地表高程（该列最高土壤体元顶面，m）
    };
    struct Link { int to; double value; };  // 2026-12-15：地表径流分配比例 / 壤中流速率系数（1/d）
    // 2026-12-15：fill-spill 的柱类别：有下游（多方向流或台面）、场景边缘出口（open）、无出口（洼地/闭合台面）。
    enum class SurfaceKind : unsigned char { routed, outlet, pit };

    void buildRouting(const VoxelebIO& scene);
    void routeSurface(std::size_t column, double runoffMm, std::vector<double>& target, double& boundary,
                      double& routed) const;
    void subsurfaceFlow(double stepSeconds, std::vector<double>& inflow, std::vector<double>& outflow);
    void fillSpill();  // 2026-12-15：begin 末尾把各洼地收到的可动水按水面高程蓄积 / 溢出（见 .cpp 说明）
    // 2026-12-15：地表漫流（overlandFlow = kinematic）：节点内显式子步 Manning 漫流与 Green–Ampt 入渗交替，写 m_step、m_pond、
    //   地表水收支与漫流诊断。子步超过上限时不改任何状态、返回 false（调用方降级为 instant 并标注）。
    bool overlandKinematic(const std::array<double, 2>& pulse, double stepSeconds);
    // 启用 routing 时才按列间连通关系转移水量。
    bool routing() const { return m_input.options.lateralFlow == LateralFlowMethod::routing; }
    // 检查是否用容量桶表示冠层截留库。
    bool bucket() const { return m_input.options.interception == InterceptionMethod::bucket; }
    // 仅 fill-spill 方案维护洼地蓄水与溢流。
    bool ponding() const { return m_input.options.ponding == PondingMethod::fillSpill; }
    // 运动波漫流要求同时启用侧向汇流和积水模拟。
    bool kinematic() const {  // 2026-12-15
        return m_input.options.overlandFlow == OverlandFlowMethod::kinematic && routing() && ponding();
    }
    // Deardorff 湿叶蒸发依赖冠层截留库，单独选择不足以启用。
    bool deardorff() const { return m_input.options.wetCanopy == WetCanopyMethod::deardorff && bucket(); }
    // 2026-12-15：求解时刻有自由水面（积水 ≥ 0.01 mm）的列按自由水面蒸发（rss = 0）；更薄的积水（舍入残量、
    //   露水超渗的薄膜）只计入蒸发上限，不改表面阻抗。0.01 mm 约为半小时潜在蒸发的 1/20。
    static constexpr double kFreeWaterMm = 0.01;
    // 用求解时刻而非节点末积水判断是否按自由水面蒸发。
    bool freeWater(std::size_t k) const { return ponding() && m_pondAtSolve[k] >= kFreeWaterMm; }

    CpuWaterInput m_input;
    std::string m_backend;
    std::vector<Column> m_columns;
    std::vector<int> m_column;          // 逐体元：所属柱，-1 不参与
    std::vector<unsigned char> m_kind;  // 逐体元：1 土壤，2 叶片
    std::vector<double> m_weight;       // 逐体元：土壤 1（一个柱足迹），叶片 LAD·scale
    std::vector<int> m_meshSpectral;    // 各土壤体元的网格原谱行，非土壤为 -1
    std::vector<WaterColumnState> m_state;
    std::vector<WaterColumnStep> m_step;
    std::vector<float> m_evaporationLimit, m_transpirationLimit;
    std::size_t m_leafVoxels{}, m_reassignedLeaves{};
    bool m_begun{};
    // 2026-12-15：侧向汇流（routing）的拓扑与逐节点量。
    std::vector<std::vector<Link>> m_surfaceRoutes, m_subsurfaceRoutes;
    std::vector<std::size_t> m_order;   // 高程从高到低（平台上按离出口的步数从远到近）
    std::size_t m_routedColumns{}, m_flatColumns{}, m_pitColumns{};
    std::vector<double> m_pending;      // 待入流地表水（节点末露水超渗径流，下节点进入下游柱），持久状态
    std::vector<double> m_pendingBefore; // 本节点开始时的 m_pending（本节点 begin 作为该柱来水）
    std::vector<double> m_beginRouted, m_beginBoundary;  // begin 阶段：本柱径流流向邻柱 / 流出场景
    // 2026-12-15：冠层截留（bucket）。
    std::vector<double> m_canopy;       // 截留量（mm，持久状态）
    std::vector<double> m_canopyBefore, m_canopyAfterRain, m_interceptedRain, m_interceptedIrrigation;
    // 2026-12-15：逐列土壤光谱。
    std::vector<int> m_voxelRow; // 同一柱可有多个土壤网格，各自按绑定 BSM 取变体。
    bool m_spectrumPerColumn{}, m_spectrumWarned{};
    std::string m_spectrumNote{"field-mean"};
    std::vector<double> m_upstream;     // 2026-12-15：本节点 begin 时上游柱流入的地表径流（mm）
    // 2026-12-15：积水（fill-spill）与湿叶（deardorff）。
    std::vector<SurfaceKind> m_surfaceKind;
    std::vector<std::array<int, 8>> m_neighbour;      // 8 邻柱下标（kOffsets 顺序），-1 无
    std::vector<std::size_t> m_orderPosition;  // 柱在 m_order 中的位置（溢流下行时按拓扑序处理）
    std::vector<double> m_pond, m_pondBefore, m_pondAtSolve, m_cumulative;
    std::vector<double> m_surfaceIn, m_surfaceOut;   // 本节点地表水列间（及洼地蓄积）流入 / 流出（mm）
    std::vector<double> m_pitVolume;                 // begin：流入无出口柱、待洼地蓄积的可动水（mm）
    std::vector<double> m_fwet, m_wetLimit;          // 逐柱湿叶比例与湿叶供水上限
    std::size_t m_outletColumns{}, m_pitColumnsFill{}, m_lakeCount{}, m_lakeColumns{};
    double m_lakeBoundary{};                          // 本节点洼地溢出到场景外（经边缘出口）的量（全部柱求和，mm）
    bool m_lakeDegraded{};
    // 2026-12-15：地表漫流（kinematic）。
    double m_dx{1.0};                                 // 柱水平间距（m）
    std::vector<unsigned char> m_outside;             // 逐柱：open 边界出口柱的场景外方向位（kOffsets 顺序）
    struct OverlandReport {
        bool active{};          // 本节点按 kinematic 求解
        bool degraded{};        // 子步超限，降级为 instant
        long substeps{};
        double minStepSeconds{}, maxVelocityMs{}, maxCourant{}, boundaryOutflowMm{};
        double binSeconds{};
        std::vector<double> boundaryMm, pondMm, infiltrationMm;  // 逐时段（全场平均 mm；积水为时段末）
    } m_overland;
    std::size_t m_overlandDegradedNodes{};
};

} // namespace histream::voxeleb
