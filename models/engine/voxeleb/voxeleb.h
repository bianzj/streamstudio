// ==========================================================================
// 文件：voxeleb.h
// 功能：VoxelEB 模式（体元能量平衡）的顶层控制类 Voxeleb 声明
// 主要模块：
//   1. 组件成员：几何、场景、成分、管线、虚拟屏幕、缓冲、描述符、命令（各为独立类的共享指针）
//   2. 生命周期接口：setup / upload / create / run / runObserver / destroy
//   3. 输入上传：设置、气溶胶、气象、defined 参数；节点级更新 updateMeteo、applyShortwaveSplit
//   4. 输出接口：output / outputTxt / outputVoxel / outputFluidSlices
// 数据流：FileIO（工程文件）→ upload* → VoxelebIO（CPU 数据与 Vulkan 句柄）
//   → create（缓冲/描述符/管线）→ run（逐时间节点、逐角度求解）→ output*
// 与其他文件的关系：实现在 voxeleb.cpp；全部状态存放于 voxelebio.h 的 VoxelebIO；
//   GPU 资源由本目录的 buffer、descriptor、command、pipeline 组件管理。
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#ifndef FIELD_VOXELEB_H
#define FIELD_VOXELEB_H

#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include "voxelebio.h"
#include "../shared/histream/structs.h"
#include "../shared/geometry/geometry.h"
#include "../shared/histream/compo.h"
#include "../shared/geometry/scene.h"
#include "pipeline.h"
#include "../shared/histream/virtualscreen.h"
#include "buffer.h"
#include "../shared/histream/accelstruct.h"
#include "descriptor.h"
#include "command.h"
#include "../shared/histream/utils.h"
#include "../shared/physics/energy_convergence.h"
#include "../shared/physics/voxel_microwave.h"

namespace histream::voxeleb { class VoxelWaterField; struct CpuWaterInput; }  // 2026-12-15：逐体元土壤水柱（voxel_water_field.h）
namespace histream::water_optics { class SoilSpectrumVariants; }  // 2026-12-15：逐列土壤光谱变体表（cpu_water_optics.h）
// Common process-output contract. Native runs fill these host arrays directly;
// Vulkan downloads the same records before validation and serialization.
struct VoxelHostOutput {
    std::vector<VoxelDir> directions;
    std::vector<VoxelNetRad> radiation;
    std::vector<VoxelHeatflux> flux;
    std::vector<VoxelTempe> temperatures;
    std::vector<VoxelPnet> photons;
    std::vector<VoxelRss> resistance;
    std::vector<TLAST> profile;
    // 原生 CPU 用同一份求解判定生成节点诊断和退出码。主机校验只能追加警告，不能抹掉普通告警。
    stream_engine::EnergyConvergenceDecision decision{stream_engine::EnergyConvergence::Passed, false};
    stream_engine::EnergyConvergence nodeConvergence(const VoxelebIO& io) const {
        return io.nodeStateSuspect || io.energyRetainedPreviousStateCount
            ? stream_engine::EnergyConvergence::Warning : decision.status;
    }
};

// 类：VoxelEB 驱动入口。组织各组件和逐节点工作状态，场景与设备资源集中在 VoxelebIO。
class Voxeleb {
public:
    // 组装几何、场景、观测和 GPU 调度组件；此时尚未创建场景设备缓冲。
    Voxeleb(){
        m_pGeometry = std::make_shared<Geometry>();
        m_pScene = std::make_shared<Scene>();
        m_pCompo = std::make_shared<Compo>();

        m_pPipeline = std::make_shared<Pipeline>();
        m_pVirtual  = std::make_shared<VirtualScreen>();
        m_pBuffer = std::make_shared<Buffer>();
        m_pDescriptor = std::make_shared<Descriptor>();
        m_pCommand = std::make_shared<Command>();
    };


    // 生命周期：setup（配置 Vulkan 上下文和分配器）→ upload（读入工程数据）→
    //   create（建 GPU 资源）→ run / runObserver（求解）→ destroy（释放）。
    bool setup(AppSetting &appsetting, std::shared_ptr<VoxelebIO> &voxellstio);
    bool upload(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &voxellstio);
    bool create(std::shared_ptr<VoxelebIO> & modelio);
    int run(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio);
    bool runObserver(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio,
                     const std::string& manifestPath);
    bool destroy( std::shared_ptr<VoxelebIO> &modelio);



    // 设置与外部输入：运行参数、气溶胶、气象、defined 参数的读入与更新。
    bool updateSetting(std::shared_ptr<VoxelebIO> &voxellstio);
    bool uploadSetting(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &voxellstio);

    bool uploadAero(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &voxellstio);



    bool uploadMeteo(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio);
    bool updateMeteo(std::shared_ptr<VoxelebIO> &modelio, int knode);
    // Per-node direct/diffuse split of Rin (light.diffuseFractionMode); logs
    // SHORTWAVE_SPLIT and, in erbs mode, re-uploads LightSet and atomconds.
    void applyShortwaveSplit(std::shared_ptr<VoxelebIO> &modelio, int knode);

    // 输出：按时间节点/角度（/位置）写结果；体元量、流体切片等另有专用接口。
    // capture（可空，2026-12-16 control.voxelSensitivity）：只把成品影像（与 TIFF 同一数值）放进 capture，不写文件、不出微波产品。
    void output(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio, int knode, int kangle, int kpos = -1,
                std::vector<float>* capture = nullptr);
    // 读回体元当前受光/阴影温度、受光比例与土壤水分（体元微波、毫米波雷达用；缓冲不存在时为空）。
    void downloadVoxelState(std::shared_ptr<VoxelebIO>& modelio, std::vector<histream::mw3d::VoxelTempState>& temps,
                            std::vector<float>& soilMoisture);
    void outputTxt(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio, int kangle);
    void outputVoxel(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio, const VoxelHostOutput* host = nullptr);
    void outputFluidSlices(std::shared_ptr<VoxelebIO> &modelio);


    std::shared_ptr<Geometry> m_pGeometry;
    std::shared_ptr<Scene> m_pScene;
    std::shared_ptr<Compo> m_pCompo;
    std::shared_ptr<Pipeline> m_pPipeline;
    std::shared_ptr<VirtualScreen> m_pVirtual;
    std::shared_ptr<Buffer>  m_pBuffer;
    std::shared_ptr<Descriptor> m_pDescriptor;
    std::shared_ptr<Command> m_pCommand;
    std::vector<Meteo> m_stableMeteos;

    bool uploadDefined(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio);

    // 2026-12-15：逐体元土壤水柱（configuration.scene.soilWater 或 STREAM_ENGINE_VOXEL_WATER；与原生 CPU 共用
    //   voxel_water_field.h）。setup：建柱并统一饱和含水量；begin：节点开始前写 voxelAirs 的 soilMoisture / waterLimit /
    //   rootStress 并按全场平均表层含水量更新 BSM 光谱；finish：节点末读回逐体元潜热更新水柱。任何一步失败只警告并
    //   回到固定含水量（健壮优先）。
    std::shared_ptr<histream::voxeleb::VoxelWaterField> m_water;
    bool m_waterOptical = false;
    // 2026-12-15：在 upload 末尾（建 GPU 缓冲之前）读一次水量配置；per-column 土壤光谱时在光谱表末尾预留 BSM 变体行。
    std::shared_ptr<histream::voxeleb::CpuWaterInput> m_waterInput;
    std::shared_ptr<histream::water_optics::SoilSpectrumVariants> m_soilSpectra;
    void reserveSoilSpectra(std::shared_ptr<FileIO>& fileio, std::shared_ptr<VoxelebIO>& modelio);
    void setupSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio);
    void beginSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode);
    void finishSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode);
    // 2026-12-15：三维栅格参数的土壤含水量（不开 soilWater 时）：首个节点写诊断与逐列 BSM 光谱变体，有时间维时逐节点
    //   重写 voxelAirs.soilMoisture。开 soilWater 时以水量平衡为准（栅格只作初值，见 buffer.cpp / setupSoilWater）。
    void beginSurfaceRasters(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode);
    bool m_rasterSoilDone = false;
    void downloadDeviceBuffer(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& source, void* destination, VkDeviceSize bytes);
    void uploadDeviceBuffer(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& destination, const void* source, VkDeviceSize bytes);
    // 2026-12-17：带偏移的设备缓冲区间 ↔ 主机（敏感度快照 Rads 缓冲的成像环境区）。upload = true 写入设备。
    void copyDeviceRange(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& buffer, VkDeviceSize offset, void* host,
                         VkDeviceSize bytes, bool upload);

    // 2026-12-16：control.voxelSensitivity（voxel_sensitivity.h）。过境节点 runEB 提交温度历史之前把会被迭代或 updateTp
    //   改写的逐体元状态读回主机（snapshot）；节点产品输出后 runSensitivity 逐组从它热启动、成像、写中心差分影像，
    //   最后恢复快照并重新提交温度历史（运行结束时的 GPU 状态与未配置时相同）。
    struct SensitivitySnapshot {
        bool valid{false};
        std::vector<VoxelTempe> tempe;
        std::vector<TLAST> tlast;
        std::vector<glm::vec2> memory;
        std::vector<VoxelAir> air;
        std::vector<VoxelRss> rss;
        std::vector<VoxelRaa> raa;
        std::vector<VoxelHeatflux> flux;
        std::vector<VoxelNetRad> netRad;
        std::vector<VoxelPnet> pnet;
        std::vector<VoxelDir> dir;
        std::vector<int> spectralRows;
        // 2026-12-17：Rads 缓冲的光学成像多次散射环境区（只由短波散射 stage 3 写、成像读；土壤组重算短波会改写它）。
        //   方向场部分每次 TIR pass 重写、天空透过率缓存每次短波重算，不需要快照。m_pSurfLBuffer 未创建（buffer.cpp 已注释）。
        std::vector<unsigned char> environment;
        VkDeviceSize environmentOffset{0};
    };
    SensitivitySnapshot m_sensitivity;
    void sensitivitySnapshot(std::shared_ptr<VoxelebIO>& modelio, bool restore);
    void runSensitivity(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode, double nodeSeconds);
};


#endif //FIELD_VOXELEB_H
