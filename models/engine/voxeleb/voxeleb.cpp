#include <nlohmann/json.hpp>  // 2026-12-15：须先于定义同名宏的工程头文件（voxel_water_field.h 间接使用）
#include "../shared/histream/vkcheck.h"
#include "../shared/io/engine_environment.h"
// ==========================================================================
// 文件：voxeleb.cpp
// 功能：VoxelEB 模式（体元能量平衡）的顶层流程实现：初始化、数据上传、逐时间节点求解与输出
// 主要模块/步骤：
//   1. 匿名命名空间工具：光学/热红外波长判别、普朗克反演亮温、波段名称
//   2. setup / upload / uploadSetting / updateSetting：初始化 Vulkan 与分配器，读入工程设置
//   3. uploadMeteo / updateMeteo / applyShortwaveSplit：气象序列加载，逐节点更新 GPU 气象缓冲
//      与短波直散分离
//   4. create / run / runObserver / destroy：创建 GPU 资源、能量平衡与辐射求解、观测输出、释放
//   5. output / outputTxt / outputVoxel / outputFluidSlices 等：结果写出
// 数据流：FileIO（工程 XML、气象）→ VoxelebIO（CPU 数据）→ buffer/descriptor/pipeline/command
//   创建 GPU 资源 → 逐时间节点更新气象并求解 → 输出影像/体元/能量收支
// 与其他文件的关系：声明见 voxeleb.h，状态见 voxelebio.h；场景和几何由共享组件构建，
//   短波直散分离见 shared/physics/shortwave_split.h。
// 约定：长度 m；气象字段 Ta 保留 °C，流体背景温度和地表状态按需转换为 K；
//   光学波段输出反射因子，热红外按设置输出辐亮度或亮温。
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#include "../shared/histream/buffercheck.h"
#include "../shared/histream/readback.h"
#include "../shared/compute/cpu_executor.h"
#include "../shared/io/engine_environment.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>
#include <omp.h>
#include <gdal_priv.h>
#include "../shared/io/projectjson.h"
#include "voxeleb.h"
#include "fluid_raster.h"
#include "../shared/physics/atmosphere_lut.h"
#include "../shared/physics/voxel_microwave.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一：共用公式库
#include "../shared/histream/energy_output.h"
#include "../shared/physics/shortwave_split.h"
#include "../shared/physics/physical_flow.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/voxelmerge_stats.h"
#include "voxel_water_field.h"  // 2026-12-15：逐体元土壤水柱（与原生 CPU 共用）
#include "voxel_sensitivity.h"  // 2026-12-16：control.voxelSensitivity（与原生 CPU 共用）
#include <chrono>

namespace {

// 作用：主机端分段计时（STREAM_ENGINE_VOXEL_PASS_TIMING=1 时与 PASS_TIMING 一起打印，默认不计时、不输出）。
//   lap(name) 记录距上一次 lap 的毫秒数，析构时打印一行 HOST_TIMING。
class HostTiming {
public:
    // 开启主机计时时记录节点、作用域和首个时间戳。
    HostTiming(const char* scope, int node) : m_enabled(voxelflags::passTimingEnabled())
    {
        if (!m_enabled) return;
        m_line << "HOST_TIMING\t" << scope << "\tnode=" << node;
        m_last = std::chrono::steady_clock::now();
    }
    // 作用域结束后一次性打印本节点的各段耗时。
    ~HostTiming() { if (m_enabled) std::cout << m_line.str() << std::endl; }
    // 禁止复制同一计时作用域，避免析构时重复输出。
    HostTiming(const HostTiming&) = delete;
    // 禁止赋值覆盖尚未输出的计时记录。
    HostTiming& operator=(const HostTiming&) = delete;
    // 将距上次记录的毫秒数附到当前行，并重置分段起点。
    void lap(const char* name)
    {
        if (!m_enabled) return;
        const auto now = std::chrono::steady_clock::now();
        m_line << '\t' << name << "_ms=" << std::chrono::duration<double, std::milli>(now - m_last).count();
        m_last = now;
    }
private:
    bool m_enabled;
    std::ostringstream m_line;
    std::chrono::steady_clock::time_point m_last;
};

// 作用：把 [0, count) 分块并行执行 body(begin, end)；body 内抛出的异常在主线程重抛。
//   只用于各下标互不依赖的计算；与顺序有关的浮点求和不要放进来（会改变末位）。
template <typename Body>
void parallelVoxels(size_t count, size_t grain, Body&& body)
{
    const int threads = std::clamp(omp_get_max_threads(), 1, 32);  // 上限与 facetrtcore.cpp 的 cpuThreadCount 相同
    histream::cpu::parallelRanges(count, grain, threads, std::forward<Body>(body));
}

// 作用：按体元顺序写定长 float 记录：fill(voxel, record) 并行填满一块，再整块写出。
//   文件内容与逐体元写出相同；分块是为了限制大场景的额外内存。
template <typename Fill>
void writeVoxelRecords(std::ofstream& stream, size_t count, size_t recordFloats, Fill&& fill)
{
    constexpr size_t blockBytes = size_t{64} << 20;
    const size_t block = std::max<size_t>(1, blockBytes / (recordFloats * sizeof(float)));
    std::vector<float> records(std::min(count, block) * recordFloats);
    for (size_t first = 0; first < count; first += block) {
        const size_t rows = std::min(block, count - first);
        parallelVoxels(rows, 4096, [&](size_t begin, size_t end) {
            for (size_t row = begin; row < end; ++row) fill(first + row, records.data() + row * recordFloats);
        });
        stream.write(reinterpret_cast<const char*>(records.data()),
                     static_cast<std::streamsize>(rows * recordFloats * sizeof(float)));
    }
}

// 作用：判断波长是否属于光学（反射）波段。波长 ≤ 2.5 视为微米并换算为 nm，
//   换算后 ≤ 2500 nm 即为光学波段，其余按热红外处理。
bool isOpticalWavelength(float wavelength)
{
    const float wavelengthNanometers = wavelength <= 2.5f
        ? wavelength * 1000.0f : wavelength;
    return wavelengthNanometers <= 2500.0f;
}

// 作用：由单色辐亮度反演亮温（普朗克函数的逆）。
// 输入：波长（> 50 视为 nm，否则视为 µm）、辐亮度（W m-2 sr-1 µm-1）；输出：亮温 K，
//   辐亮度非有限或 ≤ 0 时返回 0。
// 说明：c1 = 2hc²（W µm4 m-2 sr-1），c2 = hc/k（µm·K），T = c2 / (λ·ln(c1/(L·λ^5) + 1))。
float inversePlanckTemperature(float wavelengthNanometers, float radiance)
{
    if (!std::isfinite(radiance) || radiance <= 0.0f) {
        return 0.0f;
    }
    // CODATA 2018, the same constants as atmosphere_lut.h, facetrtcore.cpp, voxelrt.cpp, shader/functions.glsl and STREAM (2026-11-28).
    constexpr double c1 = 1.19104297239718841e8;
    constexpr double c2 = 14387.768775039338;
    const double wavelengthMicrometers = wavelengthNanometers > 50.0f
        ? static_cast<double>(wavelengthNanometers) / 1000.0
        : static_cast<double>(wavelengthNanometers);
    const double denominator = wavelengthMicrometers *
        std::log(c1 /
            (static_cast<double>(radiance) *
             std::pow(wavelengthMicrometers, 5.0)) + 1.0);
    return denominator > 0.0
        ? static_cast<float>(c2 / denominator)
        : 0.0f;
}

// 作用：生成各波段的输出名称与单位：光学波段为反射率，热红外波段按
//   temperatureOutput 选择亮温（K）或光谱辐亮度。
std::vector<std::string> voxelebBandNames(const std::vector<float>& waves,
                                          bool temperatureOutput)
{
    std::vector<std::string> names;
    names.reserve(waves.size());
    for (const float wave : waves) {
        std::ostringstream label;
        if (isOpticalWavelength(wave)) {
            label << "Reflectance [-] @ " << wave << " nm";
        } else if (temperatureOutput) {
            label << "Brightness temperature [K] @ " << wave << " nm";
        } else {
            label << "Spectral radiance [W m-2 sr-1 um-1] @ " << wave << " nm";
        }
        names.push_back(label.str());
    }
    return names;
}

// 写入节点收敛统计，在日志中标明是否超过允许失败比例及诊断文件位置。
void writeConvergenceDiagnostic(const VoxelebIO& io, const std::filesystem::path& directory,
                                double maximum, stream_engine::EnergyConvergence convergence, const char* backend = "vulkan")
{
    using namespace stream_engine;
    const auto failed = io.energyFailedVoxelCount;
    const auto active = io.energyActiveVoxelCount;
    const auto path = directory / ("energy_balance_node=" + std::to_string(io.k_node) + ".json");
    const ProjectJson::Json summary{
        {"schemaVersion", 1}, {"kind", "voxel-energy-balance-diagnostics"}, {"backend", backend},
        {"node", io.k_node}, {"julianTime", io.meteo.t}, {"temperatureIterations", io.energyIterations},
        {"budgetResidualToleranceWm2", 2.0}, {"budgetStatesOutsideTolerance", io.energyFinalUnconvergedStateCount},
        {"budgetResidualWithinTolerance", failed == 0}, {"failedUnits", failed}, {"totalUnits", active},
        {"unconvergedFraction", unconvergedFraction(failed, active)}, {"convergenceStatus", energyConvergenceStatus(convergence)},
        {"maxUnconvergedFraction", maximum}, {"stateCommitted", io.energyStateCommitted},
        {"exceedsMaxUnconvergedFraction", io.energyExceededMaximum},
        {"retainedPreviousStateUnits", io.energyRetainedPreviousStateCount}};
    std::ofstream diagnostic(path, std::ios::trunc);
    diagnostic << summary.dump(2) << '\n';
    diagnostic.close();
    if (!diagnostic) throw std::runtime_error("Cannot save VoxelEB convergence diagnostics: " + path.string());
    std::cout << "ENERGY_CONVERGENCE\tnode=" << io.k_node << "\tfailedUnits=" << failed
              << "\ttotalUnits=" << active << "\tconvergenceStatus=" << energyConvergenceStatus(convergence)
              << "\texceedsMax=" << (io.energyExceededMaximum ? 1 : 0)
              << "\tdiagnostics=" << path.string() << std::endl;
}

} // namespace

// 模块：初始化。从 appsetting 取 Vulkan 设备/队列，初始化命令池、资源分配器、调试工具，
//   查询光追属性，并按需设置 SBT 与加速结构构建器。
bool Voxeleb::setup(AppSetting &appsetting, std::shared_ptr<VoxelebIO> &modelio){


    modelio->m_device = appsetting.m_context.m_device;
    modelio->m_physicalDevice = appsetting.m_context.m_physicalDevice;
    modelio->m_instance = appsetting.m_context.m_instance;
    modelio->m_queues = appsetting.m_queues;
    modelio->m_queue =  modelio->m_queues[eGCT].queue;
    modelio->m_queueIndex = modelio->m_queues[eGCT].familyIndex;
    //    m_instance = appSetting.m_context.m_instance;
//    m_device = appSetting.m_context.m_device;
//    m_physicalDevice = appSetting.m_context.m_physicalDevice;
//    m_queues = appSetting.m_queues;


//    VkCommandPoolCreateInfo poolCreateInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
//    poolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
//    vkCreateCommandPool(modelio->m_device, &poolCreateInfo, nullptr, &modelio->m_cmdPool);

    modelio->m_genCmdBuf.init(modelio->m_device,modelio->m_queueIndex);


//    VkPipelineCacheCreateInfo pipelineCacheInfo{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
//    vkCreatePipelineCache(modelio->m_device, &pipelineCacheInfo, nullptr, &modelio->m_pipelineCache);

    modelio->m_pAlloc  = std::make_shared<Allocator>();
    modelio->m_pAlloc->init(modelio->m_instance, modelio->m_device, modelio->m_physicalDevice);
    modelio->m_debug.setup(modelio->m_device);

    VkPhysicalDeviceProperties2 rayTracingProperties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    rayTracingProperties.pNext = &(modelio->m_rtProperties);
    vkGetPhysicalDeviceProperties2(modelio->m_physicalDevice, &rayTracingProperties);

    if (modelio->useSBTWrapper)
    {
        modelio->m_sbtWrapper.setup(modelio->m_device, modelio->m_queueIndex, modelio->m_pAlloc.get(), modelio->m_rtProperties);
    }

    modelio->m_pAccelStruct->m_rtBuilder.setup(modelio->m_device, modelio->m_pAlloc.get(),modelio->m_queueIndex);



    return true;

}




// 模块：读入工程数据。顺序：defined 参数 → 成分属性 → 设置 → 场景 → 几何 → 气象 → 气溶胶；
//   设置必须先于场景构建，因为 hex 提取开关在场景构建时使用。
bool Voxeleb::upload(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio){

    // auto & fileio = modelio->m_fileio;
    // auto & meshio = modelio->m_meshio;

    HostTiming timing("upload", -1);
    uploadDefined(fileio,modelio);
    timing.lap("defined");
    m_pCompo->createCompProperty(fileio, modelio);
    timing.lap("properties");
    // Hex extraction is part of scene construction, therefore its control
    // flag must be loaded before createPrimObjScene.
    uploadSetting(fileio, modelio);
    m_pScene->createPrimObjScene(fileio, modelio);
    timing.lap("scene");
    // STREAM_ENGINE_VOXEL_MERGE_STATS=1|only: read-only two-level (fixscale) potential table; no behaviour change.
    voxelmerge::report(modelio, "VoxelEB");
    m_pGeometry->createGeometry(fileio,modelio);
    timing.lap("geometry");
//    defineOPO(modelio);
    uploadMeteo(fileio,modelio);
    // 2026-12-15：三维栅格参数（surface_raster.h，与原生 CPU 同一函数）：植被 LAI / 冠层高度写逐体元 leafDensity（建 GPU
    //   缓冲之前）；土壤含水量在 buffer.cpp 写入 voxelAirs.soilMoisture，逐节点（有时间维时）与光谱变体在 beginSurfaceRasters。
    modelio->surfaceRasters = histream::surface_raster::prepare(fileio->m_pVoxelebXml->scenexml.surfaceRastersJson,
        fileio->m_pVoxelebXml->scenexml.background, *modelio,
        histream::surface_raster::nodeTime(*modelio, modelio->startTimeNode), "VoxelEB");
    uploadAero(fileio, modelio);
    reserveSoilSpectra(fileio, modelio);  // 2026-12-15：逐列土壤光谱变体行（须在 create 建光谱缓冲之前）
    timing.lap("meteoAndRasters");

    return true;
}

// 2026-12-15：读一次水量配置（工程键 / 环境变量，与原生 CPU 同一入口），per-column 土壤光谱且背景为 BSM 时在
//   spectrals / fixedSpectrals 末尾预留变体行（cpu_water_optics.h，与原生 CPU 同一函数）。失败只提示，回到 field-mean。
void Voxeleb::reserveSoilSpectra(std::shared_ptr<FileIO>& fileio, std::shared_ptr<VoxelebIO>& modelio)
{
    m_soilSpectra.reset();
    m_rasterSoilDone = false;
    m_waterInput = std::make_shared<histream::voxeleb::CpuWaterInput>(
        histream::voxeleb::CpuWaterInput::read(false, fileio->m_pVoxelebXml->scenexml.soilWaterJson));
    // 2026-12-15：三维栅格参数的土壤含水量（不开 soilWater 时）同样按列取 BSM 变体行，饱和含水量取材质与栅格最大值的较大者。
    const bool rasterSoil = !m_waterInput->enabled && modelio->surfaceRasters && modelio->surfaceRasters->soil();
    if (rasterSoil) {
        auto variants = std::make_shared<histream::water_optics::SoilSpectrumVariants>();
        double saturation = modelio->surfaceRasters->soilMaximum();
        const auto& mesh = *modelio->m_meshio;
        if (!mesh.meshLinks.empty() && mesh.meshLinks[0].bioId >= 0 && size_t(mesh.meshLinks[0].bioId) < mesh.soilsets.size()) {
            const float value = mesh.soilsets[mesh.meshLinks[0].bioId].SatWater;
            saturation = std::max(saturation, double(value));
        }
        if (variants->reserve(*fileio, *modelio, std::clamp(saturation, 0.05, 1.0), 0.01)) m_soilSpectra = variants;
        else modelio->surfaceRasters->warn(std::string("土壤光谱不随栅格含水量变化（") + variants->reason() + "）");
        return;
    }
    if (!m_waterInput->enabled ||
        m_waterInput->options.soilSpectrum != histream::voxeleb::SoilSpectrumMethod::perColumn) return;
    auto variants = std::make_shared<histream::water_optics::SoilSpectrumVariants>();
    if (variants->reserve(*fileio, *modelio, m_waterInput->config.saturation, m_waterInput->options.soilSpectrumStep))
        m_soilSpectra = variants;
    else
        std::cout << "VOXEL_WATER\tsoilSpectrum\tper-column variants not reserved (" << variants->reason()
                  << "); field-mean" << std::endl;
}

// 模块：从工程 XML（sensor/setting/light/fluid/scene）复制运行设置到 VoxelebIO。
bool Voxeleb::uploadSetting(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio) {

    modelio->n_wave = fileio->m_pVoxelebXml->sensorxml.waves.size();
    modelio->n_angle = fileio->m_pVoxelebXml->sensorxml.viewAngles.size();
    modelio->isTemperature =  fileio->m_pVoxelebXml->sensorxml.isTemperature;
    modelio->isDisplay = fileio->m_pVoxelebXml->sensorxml.isDisplay;
    modelio->isAlbedo = fileio->m_pVoxelebXml->sensorxml.isAlbedo;
    modelio->isImage = fileio->m_pVoxelebXml->sensorxml.isImage;
    modelio->isRadiationProcess = fileio->m_pVoxelebXml->sensorxml.isRadiationProcess;
    modelio->isEnergyProcess = fileio->m_pVoxelebXml->sensorxml.isEnergyProcess;
    // 2026-12-16：control.voxelSensitivity（建 Vcmax 倍数缓冲前就要知道）。
    modelio->sensitivityConfigured = !fileio->m_pVoxelebXml->settingxml.voxelSensitivityGroups.empty();
    // 兼容旧工程：只给出笼统的 isProcess 时按能量过程处理。
    if (!modelio->isRadiationProcess && !modelio->isEnergyProcess &&
        fileio->m_pVoxelebXml->sensorxml.isProcess) {
        modelio->isEnergyProcess = true;
    }
    modelio->isProcess = modelio->isRadiationProcess || modelio->isEnergyProcess ||
                         fileio->m_pVoxelebXml->sensorxml.isProcess;
    modelio->imageSize = fileio->m_pVoxelebXml->sensorxml.resolution;
    modelio->maxDepth = fileio->m_pVoxelebXml->settingxml.maxDepth;
    modelio->n_sample = fileio->m_pVoxelebXml->settingxml.n_sample;
    modelio->heterogeneousVoxel = fileio->m_pVoxelebXml->settingxml.heterogeneousVoxel;
    modelio->periodicNeighborCount =
        fileio->m_pVoxelebXml->settingxml.periodicNeighborCount;
    modelio->skyboxEnabled = fileio->m_pVoxelebXml->settingxml.skyboxEnabled;
    modelio->setting.n_jump = fileio->m_pVoxelebXml->settingxml.spectralAccelerationWidth;
    modelio->vegetationTemperatureMethod =
        fileio->m_pVoxelebXml->settingxml.vegetationTemperatureMethod;
    modelio->shortwaveScatteringOrders =
        fileio->m_pVoxelebXml->settingxml.shortwaveScatteringOrders;
    modelio->setting.maxStep = fileio->m_pVoxelebXml->settingxml.radiationMaxSteps;
    modelio->voxelFlags = voxelflags::resolve(fileio->m_pVoxelebXml->settingxml.voxelDirectionRotation,
        fileio->m_pVoxelebXml->settingxml.voxelDirectionRotationBlock, fileio->m_pVoxelebXml->settingxml.voxelEmptySkip,
        fileio->m_pVoxelebXml->settingxml.voxelProxyGeometry);
    modelio->diffuseFractionMode = fileio->m_pVoxelebXml->lightxml.diffuseFractionMode;
    // 固定直射比例限幅到 [0, 1]；nodeDirectFraction 初值同它，erbs 模式下逐节点更新。
    modelio->fixedDirectFraction = std::clamp(fileio->m_pVoxelebXml->lightxml.direct, 0.0f, 1.0f);
    modelio->nodeDirectFraction = modelio->fixedDirectFraction;
    modelio->fluid = fileio->m_pVoxelebXml->fluidxml;
    // The local-exchange closure replaces the surface-layer profile by a
    // local-wind bulk formula, so it has no scene surface layer to correct.
    modelio->stabilityCorrection = fileio->m_pVoxelebXml->settingxml.stabilityCorrection;
    modelio->urbanCanyon = fileio->m_pVoxelebXml->settingxml.urbanCanyon;
    modelio->heatRoughnessKb = std::max(0.0f, fileio->m_pVoxelebXml->settingxml.heatRoughnessKb);
    // 2026-12-09 方法选项（决定 #3、#5、#6、#7）。
    modelio->urbanRoughnessMethod = fileio->m_pVoxelebXml->settingxml.urbanRoughnessMethod;
    modelio->canopyResistanceNetwork = fileio->m_pVoxelebXml->settingxml.canopyResistanceNetwork;
    modelio->soilBottomBoundary = fileio->m_pVoxelebXml->settingxml.soilBottomBoundary;
    modelio->skyAngularModel = fileio->m_pVoxelebXml->settingxml.skyAngularModel;
    if (modelio->stabilityCorrection && modelio->fluid.localExchange) {
        std::cout << "STABILITY_CORRECTION\tdisabled\treason=fluid.localExchange uses a local-wind bulk closure" << std::endl;
        modelio->stabilityCorrection = false;
    }
    modelio->terrainEnvironment = fileio->m_pVoxelebXml->scenexml.background.terrainEnvironment;

    return true;
}

// 模块：把 VoxelebIO 中的设置同步到推送常量 setting（VoxelLstSetting）。
// 说明：setting.voxelSize 的竖直分量被改写为按场景高度和表面步长取整的格数。
bool Voxeleb::updateSetting(std::shared_ptr<VoxelebIO> &modelio){

    // auto &opo = modelio->m_opo;

    // auto &sceneio = modelio->m_sceneio;

    modelio->setting.imageSize = modelio->imageSize;
    modelio->setting.n_wave = modelio->n_wave;
    modelio->setting.scale = modelio->stepsize_surface;
   // modelio->setting.isTemperature = modelio->isTemperature;
    modelio->setting.isDisplay = modelio->isDisplay;
    // 传输选项由 shared/geometry/voxelflags.h 统一解析项目配置与环境变量。
    modelio->setting.voxelFlags = modelio->voxelFlags;
    modelio->setting.maxDepth = modelio->maxDepth;
    modelio->setting.n_sample = modelio->n_sample;
    modelio->setting.voxelSize = modelio->voxelSize_XZY;
    // Vertical cell count bounds the turbid-cell traversal in the shaders.
    modelio->setting.voxelSize.y = std::max(1, static_cast<int>(std::ceil(
        modelio->sceneSize_XYZ.z / std::max(0.01f, modelio->stepsize_surface))));
    modelio->setting.voxelCount = voxelflags::testRadianceVoxels(modelio->n_voxel);
    modelio->setting.periodicNeighborCount = modelio->periodicNeighborCount;
    modelio->setting.skyboxEnabled = modelio->skyboxEnabled ? 1 : 0;


    return true;
    //modelio->setting.maxDepth = fileio->m_pXmlInput.
}


// 模块：读入气象序列（meteos、atomconds）及直散分离所需数据，备份到 m_stableMeteos。
// 说明：初始土壤温度 Tsold 仅在 175–380 K 内才采用，否则保持 NaN（即沿用气温）。
//       2026-12-08 参数统一：有效范围由 150–400 K 改为统一的 175–380 K（与 CPU 路径、牛顿限幅一致）。
bool  Voxeleb::uploadMeteo(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio){


   const float initialSoilTemperature = fileio->m_pVoxelebXml->meteoxml.meta.Tsold;
   if (std::isfinite(initialSoilTemperature) && initialSoilTemperature >= 175.0f
       && initialSoilTemperature <= 380.0f) {
       modelio->initialSoilTemperature = initialSoilTemperature;
   }
   modelio->initialSoilProfileC = fileio->m_pVoxelebXml->meteoxml.initialSoilProfileC;
   fileio->readMeteo(modelio->m_defined,modelio->n_node,modelio->meteos,modelio->atomconds);
   modelio->startTimeNode = fileio->m_pVoxelebXml->meteoxml.startTimeNode;
   modelio->endTimeNode = fileio->m_pVoxelebXml->meteoxml.endTimeNode;
   modelio->meteoMeasuredSplit = fileio->m_meteoMeasuredSplit;
   modelio->meteoWindDirection = fileio->m_meteoWindDirection;
   modelio->unitShortwaveShapes = fileio->m_unitShortwaveShapes;
   m_stableMeteos = modelio->meteos;
   return true;
}

// 模块：切换到第 knode 个时间节点的气象，并写入 GPU。
// 步骤 1：检查节点范围，越界抛异常。
// 步骤 2：用 vkCmdUpdateBuffer 更新气象缓冲；若启用流体，同时重算流体子步数与环境风参数。
// 步骤 3：加传输→计算着色器的缓冲屏障，提交并等待完成。
bool Voxeleb::updateMeteo(std::shared_ptr<VoxelebIO> &modelio, int knode){

    if (knode < 0 || knode >= static_cast<int>(m_stableMeteos.size())) {
        throw std::out_of_range("VoxelEB meteorology node " + std::to_string(knode) +
                                " is outside the loaded series (" +
                                std::to_string(m_stableMeteos.size()) + ")");
    }
    modelio->meteo = m_stableMeteos[knode];

    nvvk::CommandPool cmdBufGet(modelio->m_device, modelio->m_queueIndex);
    vk::CommandBuffer cmdBuf = cmdBufGet.createCommandBuffer();
    vkCmdUpdateBuffer(cmdBuf, (*modelio->m_pMeteoBuffer).buffer, 0, sizeof(Meteo), &modelio->meteo);
    if (modelio->m_pFluidParameters) {
        // 流体子步数 = max(标量时间步给出的子步数, 流风穿越一个计算域所需子步数（上限 4096）)；
        //   时间间隔下限 0.1 s，风速下限 0；子步长为气象节点时长除以子步数。
        const float interval = std::max(0.1f, modelio->meteo.dTime);
        const float windSpeed = std::max(0.0f, modelio->meteo.u);
        const int scalarSubsteps = std::max(1, static_cast<int>(std::ceil(
            interval / std::max(0.001f, modelio->fluid.timeStep))));
        const float velocityScale = std::max(1.0f, modelio->fluidParameters.sources.w);
        const float latticeWindSpeed = windSpeed / velocityScale;
        const int domainCells = std::max(modelio->fluidGridSize.x, modelio->fluidGridSize.z);
        const int flowSubsteps = windSpeed > 0.001f
            ? static_cast<int>(std::min(4096.0,
                std::ceil(static_cast<double>(domainCells)
                    / std::max(0.01, static_cast<double>(latticeWindSpeed)))))
            : 1;
        // One domain crossing is normally sufficient for this simple steady
        // urban-flow update. Cap only this convergence estimate; an explicitly
        // requested scalar time step is still honored.
        modelio->fluidSubsteps = std::max(scalarSubsteps, flowSubsteps);
        modelio->fluidParameters.spacingTime.w = interval / modelio->fluidSubsteps;
        // 环境风：x = u·sin(风向)，z = u·cos(风向)，w = 气温 Ta + 273.15（°C → K）。
        // 按下式，0° 对应速度沿 +z，90° 对应沿 +x。
        const float direction = glm::radians(modelio->fluid.windDirection);
        modelio->fluidParameters.ambientWind = glm::vec4(
            windSpeed * std::sin(direction), 0.0f,
            windSpeed * std::cos(direction), modelio->meteo.Ta + 273.15f);
        // 2026-12-30 增强流体风：流场与参考风速成正比，每节点推进固定步数；参考层、初始廓线由气象高度、网格和城市参数给出。
        if (modelio->fluid.enabled && modelio->fluid.enhanced) {
            namespace ue = stream::unified;
            auto& p = modelio->fluidParameters;
            const float speed = std::max(windSpeed, static_cast<float>(ue::kMinWind));
            p.ambientWind.x = speed * std::sin(direction);
            p.ambientWind.z = speed * std::cos(direction);
            // 气象表给了来向时逐节点使用（+X 为北、+Z 为东，气流去向与来向相反）；否则用工程的 fluid.windDirection。
            const size_t node = static_cast<size_t>(knode);
            if (node < modelio->meteoWindDirection.size() && std::isfinite(modelio->meteoWindDirection[node])) {
                const float from = glm::radians(modelio->meteoWindDirection[node]);
                p.ambientWind.x = -speed * std::cos(from);
                p.ambientWind.z = -speed * std::sin(from);
            }
            modelio->fluidSubsteps = modelio->fluid.steps;
            p.spacingTime.w = interval / modelio->fluidSubsteps;
            const float spacing = std::max(p.spacingTime.y, 0.001f);
            const float reference = std::max(modelio->meteo.z, 2.0f);
            const int layer = std::clamp(static_cast<int>(std::floor(reference / spacing - 0.5f)),
                                         0, std::max(0, modelio->fluidGridSize.y - 2));
            p.flowModel = glm::vec4(1.0f, static_cast<float>(layer), std::min(0.05f, 0.05f * spacing), 0.0f);
            p.flowProfile = glm::vec4(0.0f, 0.0f, 0.1f, 0.0f);
            if (modelio->urbanCanyon) {
                const auto& indices = modelio->urbanIndices;
                const auto rough = ue::urbanDisplacementRoughness(modelio->urbanCanyon.roughnessMethod,
                    modelio->urbanCanyon.buildingHeight, indices.plan, indices.frontal);
                p.flowProfile = glm::vec4(static_cast<float>(modelio->urbanCanyon.buildingHeight),
                    static_cast<float>(rough.displacement), static_cast<float>(rough.z0m),
                    static_cast<float>(9.6 * indices.frontal));
            }
        }
        vkCmdUpdateBuffer(cmdBuf, modelio->m_pFluidParameters->buffer, 0,
                          sizeof(FluidParameters), &modelio->fluidParameters);
    }
    // 屏障：保证 vkCmdUpdateBuffer（传输写）对之后的计算着色器读可见。
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = (*modelio->m_pMeteoBuffer).buffer;
    barrier.offset = 0;
    barrier.size = sizeof(Meteo);
    vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, nullptr, 1, &barrier, 0, nullptr);
    if (modelio->m_pFluidParameters) {
        barrier.buffer = modelio->m_pFluidParameters->buffer;
        barrier.size = sizeof(FluidParameters);
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 1, &barrier, 0, nullptr);
    }
    cmdBufGet.submitAndWait(cmdBuf);

    return true;
}

// 模块：逐节点短波直散分离（light.diffuseFractionMode：0 固定比例，1 erbs 模型）。
// 步骤 1：取天顶角（首个角度的 sza；无角度时取 180°，视为夜间）与年积日。
// 步骤 2：调用 shortwave_split::split 得到直射比例并打印 SHORTWAVE_SPLIT 日志。
// 步骤 3：固定模式到此为止；erbs 模式下更新 LightSet 与 VNIR 的 atomconds 并重传 GPU。
void Voxeleb::applyShortwaveSplit(std::shared_ptr<VoxelebIO> &modelio, int knode)
{
    const float zenith = modelio->angles.empty() ? 180.0f : modelio->angles.front().sza;
    const int dayOfYear = static_cast<int>(std::floor(modelio->meteo.t));
    std::array<float, 2> measured{std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::quiet_NaN()};
    if (knode >= 0 && knode < static_cast<int>(modelio->meteoMeasuredSplit.size()))
        measured = modelio->meteoMeasuredSplit[static_cast<size_t>(knode)];
    const shortwave_split::Split split = shortwave_split::split(
        modelio->diffuseFractionMode, modelio->fixedDirectFraction, modelio->meteo.Rin,
        zenith, dayOfYear, measured[0], measured[1]);
    std::cout << "SHORTWAVE_SPLIT\tnode=" << knode
              << "\tmode=" << (modelio->diffuseFractionMode == shortwave_split::kModeErbs ? "erbs" : "fixed")
              << "\tsource=" << split.source
              << "\trin=" << modelio->meteo.Rin
              << "\tsza=" << zenith
              << "\tkt=" << split.clearnessIndex
              << "\tdirectFraction=" << split.directFraction << std::endl;
    if (modelio->diffuseFractionMode != shortwave_split::kModeErbs) return;
    modelio->nodeDirectFraction = split.directFraction;
    if (modelio->unitShortwaveShapes.empty() || !modelio->m_pBufferAtomcond) {
        throw std::runtime_error("VoxelEB per-node shortwave split needs the incident spectrum shapes");
    }
    // Light: shaders read LightSet.direct/diffuse (MWIR solar, low-sun merge).
    modelio->light.direct = split.directFraction;
    modelio->light.diffuse = 1.0f - split.directFraction;
    if (!modelio->angles.empty()) m_pGeometry->updateAngle(modelio, 0);
    // VNIR coefficients: fraction-1 shapes times this node's split.
    const size_t count = std::min(modelio->unitShortwaveShapes.size(), modelio->atomconds.size());
    for (size_t i = 0; i < count; ++i) {
        modelio->atomconds[i].direct = modelio->unitShortwaveShapes[i].direct * split.directFraction;
        modelio->atomconds[i].diffuse = modelio->unitShortwaveShapes[i].diffuse * (1.0f - split.directFraction);
    }
    // 把更新后的 atomconds 写回 GPU 缓冲，vkCmdUpdateBuffer 每次最多 65536 字节，故分块。
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count * sizeof(AtomCond));
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    vk::CommandBuffer command = pool.createCommandBuffer();
    // vkCmdUpdateBuffer accepts at most 65536 bytes per call.
    for (VkDeviceSize offset = 0; offset < bytes; offset += 65536) {
        const VkDeviceSize chunk = std::min<VkDeviceSize>(65536, bytes - offset);
        vkCmdUpdateBuffer(command, modelio->m_pBufferAtomcond->buffer, offset, chunk,
                          reinterpret_cast<const char*>(modelio->atomconds.data()) + offset);
    }
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
}

// 模块：读入工程定义库到 modelio->m_defined，供光谱解析与气象读取使用。
bool Voxeleb::uploadDefined(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio)
{

    fileio->readDefined(modelio->m_defined);

    return true;
}

// 模块：创建 GPU 资源。顺序：缓冲 → 描述符 → 管线（失败则返回 false）→ 命令/同步对象，
//   最后调用 updateSetting 同步推送常量。
bool Voxeleb::create(std::shared_ptr<VoxelebIO> &modelio) {


    HostTiming timing("create", -1);
    m_pBuffer->createBuffer(modelio);
    timing.lap("buffers");
    m_pDescriptor->createDescriptor(modelio);
    if (!m_pPipeline->createPipeline(modelio)) {
        return false;
    }
    m_pCommand->create(modelio);
    updateSetting(modelio);
    timing.lap("pipelines");
    return true;
}

// 模块：VoxelEB 主流程，逐时间节点做能量平衡并输出观测。
// 步骤 1：若设置了环境变量 STREAM_ENGINE_OBSERVER_MANIFEST，转入 runObserver。
// 步骤 2：启用地形环境时，写 diagnostics/terrain-environment.json 记录输入与模型假设。
// 步骤 3：清空并重写 result_statistics.txt 表头。
// 步骤 4：对 [startTimeNode, endTimeNode) 内每个节点：更新气象/太阳位置/短波直散分离 →
//   （可选）流体推进 → 能量平衡 runEB → 输出体元与逐角度观测影像。
// 返回进程退出码，警告节点仍完成后续输出。
int Voxeleb::run(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio) {
    using namespace stream_engine;
    if (const char* observer = stream_engine::environment("STREAM_ENGINE_OBSERVER_MANIFEST")) {
        return runObserver(modelio, fileio, observer) ? 0 : 1;
    }
    const double maximum = fileio->m_pVoxelebXml->settingxml.maxUnconvergedFraction;
    const auto convergenceDirectory = std::filesystem::path(modelio->projectDir) / "diagnostics";
    std::filesystem::create_directories(convergenceDirectory);
    int exitCode = 0;
    setupSoilWater(modelio, fileio);  // 2026-12-15：逐体元土壤水柱（未配置时为空，行为不变）

    // 步骤 2：地形环境诊断。JSON 中的 *Solved/*Coupled 等字段（均为 false）标明这些过程未求解。
    const auto& environment = modelio->terrainEnvironment;
    if (environment.airEnabled || environment.soilEnabled || environment.co2ValleyExcess != 0) {
        const std::filesystem::path directory = std::filesystem::path(modelio->projectDir) / "diagnostics";
        std::filesystem::create_directories(directory);
        const ProjectJson::Json metadata = {
            {"kind", "terrain-environment-input"}, {"mode", "eVoxelEB"},
            {"heightDatum", "DEM minimum; flat ground when no DEM"},
            {"airEnabled", environment.airEnabled}, {"soilEnabled", environment.soilEnabled},
            {"referenceHeight_m", environment.referenceHeight},
            {"temperatureLapseRate_K_per_m", environment.temperatureLapseRate},
            {"vaporScaleHeight_m", environment.vaporScaleHeight},
            {"drainageHeight_m", environment.drainageHeight},
            {"soilDry_m3_per_m3", environment.soilDry}, {"soilValley_m3_per_m3", environment.soilValley},
            {"soilScaleHeight_m", environment.soilScaleHeight},
            {"co2ValleyExcess_ppm", environment.co2ValleyExcess},
            {"co2ScaleHeight_m", environment.co2ScaleHeight},
            {"co2TransportSolved", false},
            {"localExchangeClosure", modelio->fluid.localExchange},
            {"airSamplingHeightRange_m", {modelio->terrainAirHeightRange.x, modelio->terrainAirHeightRange.y}},
            {"drainageModel", "prescribed common elevation; not routed HAND"},
            {"soilWaterBalance", m_water != nullptr}, {"evaporationVaporSourceCoupled", false},
            {"fluidEnabled", modelio->fluid.enabled}, {"siteCalibrationVerified", false}
        };
        std::ofstream stream(directory / "terrain-environment.json", std::ios::trunc);
        stream << metadata.dump(2) << '\n';
        stream.close();
        if (!stream) throw std::runtime_error("Cannot write terrain environment metadata");
    }


// for(int knode = 72; knode < 75;knode = knode + 1) {
    // A9-5：productFailures 提前声明，使步骤 3 的统计文件清空失败也计入产品失败（原先只打印，退出码可为 0）。
    int productFailures = 0;
    // 步骤 3：重置统计文件。
    /// 清除txt文件信息
    // 以写入模式打开文件（std::ios::trunc 会清空文件）
    std::ofstream file(modelio->projectDir + "\\result_statistics.txt", std::ios::trunc);
    // 检查是否成功打开
    if (!file.is_open()) {
        // A9-5：表头未写、旧内容可能残留，计为产品失败并继续计算（健壮优先）。
        ++productFailures;
        std::cerr << "voxeleb: warning: could not clear " << modelio->projectDir + "\\result_statistics.txt"
                  << "; result_statistics.txt may be missing its header or contain stale rows\n";
    }
    file << "t SZA SAA VZA VAA wavelength "
         << (modelio->isTemperature ? "Temperature_K" : "Radiance")
         << "\n";
    // 文件内容已被清空，无需额外操作
    file.close(); // 显式关闭（可选）


    std::cout << "PROGRESS\t5\t加载体元场景与气象驱动" << std::endl;
    std::cout << "PROGRESS\t10\t温度方法：土壤按材质 0/1/2，植被="
              << (modelio->vegetationTemperatureMethod == 0
                      ? "Ball-Berry 经验法" : "Farquhar 机制法")
              << std::endl;

    //modelio->startTimeNode = 63;
    //modelio->endTimeNode = 74;
    // 步骤 4：时间节点循环（半开区间 [startTimeNode, endTimeNode)）。
    // 2026-12-05 健壮优先：节点状态可疑（散射统计无效值、未回退的非有限体元）只把该节点标为 warning；
    // 过程/诊断文件与单个观测影像写失败只警告、其余节点照常计算，运行结束时以退出码 1 报告“有产品未写出”。
    // （productFailures 已在步骤 3 前声明，A9-5）
    physical_flow::forEnergyNodes(modelio->startTimeNode, modelio->endTimeNode, [&](int knode) {
        modelio->k_node = knode;
        if (const char* fail = stream_engine::environment("STREAM_ENGINE_VOXEL_GPU_FAIL");
            fail && std::string(fail) == "eb:" + std::to_string(knode - modelio->startTimeNode + 1)) {
            const auto* backend = stream_engine::environment("STREAM_ENGINE_COMPUTE_BACKEND");
            if (!backend || std::string(backend) != "cpu") throw VulkanExecutionError("injected voxel GPU time step failure");
        }
        modelio->nodeStateSuspect = false;

        HostTiming nodeTiming("node", knode);
        updateMeteo(modelio, knode);

        // Energy balance must use the solar position of the current meteo node.
        if (!modelio->angles.empty()) {
            m_pGeometry->updateAngle(modelio, 0);
        }
        applyShortwaveSplit(modelio, knode);

        // Explicit staggered coupling: advance the atmospheric field with the
        // latest surface temperatures, then use that wind/air state in the
        // current energy-balance solve. Updated surfaces feed the next node.
        if (modelio->fluid.enabled) {
            m_pCommand->runFluid(modelio, modelio->fluidSubsteps);
        }
        beginSurfaceRasters(modelio, fileio, knode);  // 2026-12-15：三维栅格参数（未配置时直接返回）
        beginSoilWater(modelio, fileio, knode);  // 2026-12-15：逐体元水柱反馈写入 voxelAirs（未启用时直接返回）

        // 步骤 5：未收敛比例超过阈值的节点只标注（runEB 已把它降为 Warning、仍提交状态），
        //   本节点照常出图，运行继续到下一个节点；收敛诊断在节点结束时写出。
        // 2026-12-16：control.voxelSensitivity：过境节点（最后一个节点）在提交温度历史之前快照逐体元状态。
        const bool sensitivityNode = knode == modelio->endTimeNode - 1 &&
            !fileio->m_pVoxelebXml->settingxml.voxelSensitivityGroups.empty();
        if (sensitivityNode) modelio->beforeHistoryCommit = [this, &modelio]() { sensitivitySnapshot(modelio, false); };
        const auto nodeBegin = std::chrono::steady_clock::now();
        const auto solvedConvergence = m_pCommand->runEB(modelio, maximum);
        const double nodeSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - nodeBegin).count();
        modelio->beforeHistoryCommit = nullptr;
        auto convergence = solvedConvergence;
        if (convergence == EnergyConvergence::Warning) exitCode = kEnergyConvergenceWarningExit;
        finishSoilWater(modelio, fileio, knode);  // 2026-12-15：读回逐体元潜热更新水柱
        nodeTiming.lap("energySolve");

        // 诊断（仅在设置环境变量时）：回读 VoxelTempe，按网格类型（0..5）统计向阳/背阴温度极值，
        //   输出 TEMPERATURE_RANGE 日志。
        if (stream_engine::environment("STREAM_ENGINE_TEMPERATURE_DIAGNOSTICS") != nullptr &&
            modelio->m_voxelio->m_pTempeBuffer) {
            const size_t count = static_cast<size_t>(modelio->n_voxel);
            std::vector<VoxelTempe> temperatures(count);
            const VkDeviceSize bytes = count * sizeof(VoxelTempe);
            downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pTempeBuffer, temperatures.data(), bytes);

            float minima[6], maxima[6];
            size_t typeCounts[6]{};
            std::fill_n(minima, 6, std::numeric_limits<float>::max());
            std::fill_n(maxima, 6, std::numeric_limits<float>::lowest());
            for (size_t index = 0; index < count && index < modelio->m_voxelio->voxellinks.size(); ++index) {
                const VoxelLink& voxel = modelio->m_voxelio->voxellinks[index];
                if (voxel.instanceId < 0 || voxel.instanceId >= static_cast<int>(modelio->m_instanceio->instanceLinks.size())) continue;
                const uint32_t meshId = modelio->m_instanceio->instanceLinks[voxel.instanceId].meshId;
                if (meshId >= modelio->m_meshio->meshLinks.size()) continue;
                const int type = modelio->m_meshio->meshLinks[meshId].type;
                if (type < 0 || type >= 6) continue;
                minima[type] = std::min(minima[type], std::min(temperatures[index].sunlit, temperatures[index].shaded));
                maxima[type] = std::max(maxima[type], std::max(temperatures[index].sunlit, temperatures[index].shaded));
                ++typeCounts[type];
            }
            for (int type = 0; type < 6; ++type) {
                if (typeCounts[type] == 0) continue;
                std::cout << "TEMPERATURE_RANGE\ttype=" << type << "\tcount="
                          << typeCounts[type] << "\tmin=" << minima[type]
                          << "\tmax=" << maxima[type] << std::endl;
            }
        }

        if (modelio->fluid.enabled) {
            try {
                outputFluidSlices(modelio);
            } catch (const std::exception& error) {
                ++productFailures;
                std::cerr << "voxeleb: warning: node " << knode << " fluid slice output failed (" << error.what()
                          << "); continuing\n";
            }
        }

        // 进度：10%–95% 按已完成节点数线性映射。
        const int completed = knode - modelio->startTimeNode + 1;
        const int total = std::max(1, modelio->endTimeNode - modelio->startTimeNode);
        const int progress = 10 + 85 * completed / total;
        std::cout << "PROGRESS\t" << progress << "\t能量平衡时间节点 "
                  << completed << "/" << total << " T="
                  << std::to_string(modelio->meteo.t) << std::endl;
        // Validate the completed GPU state even when process export is disabled.
        // 过程/诊断文件写失败只警告；状态校验发现问题时 outputVoxel 置 nodeStateSuspect。
        try {
            outputVoxel(modelio,fileio);
        } catch (const std::exception& error) {
            ++productFailures;
            std::cerr << "voxeleb: warning: node " << knode << " process/diagnostic output failed (" << error.what()
                      << "); continuing\n";
        }
        nodeTiming.lap("outputVoxel");
        if (modelio->nodeStateSuspect && convergence == EnergyConvergence::Passed) {
            convergence = EnergyConvergence::Warning;
            exitCode = kEnergyConvergenceWarningExit;
        }
    //
    //    if (knode == 73)
        // if (1)
        {
        // 步骤 6：观测。常规模式逐角度观测；UAV 巡航模式每个节点只观测 1 次，
        //   航点按 (knode - startTimeNode) % n_pos 轮换。
        const int observationCount = modelio->isUAVTrave ? 1 : modelio->n_angle;
        const int cruisePosition = modelio->isUAVTrave && modelio->n_pos > 0
            ? (knode - modelio->startTimeNode) % modelio->n_pos : -1;
        for (int kangle = 0; kangle < observationCount; kangle++) {
            modelio->k_angle = kangle;
            if (cruisePosition >= 0) {
                modelio->k_pos = cruisePosition;
                m_pGeometry->updateSensorPos(modelio, cruisePosition);
            } else {
                m_pGeometry->updateAngle(modelio,kangle);
            }

            Angle angle = modelio->angles[kangle];

            ////updateSetting(modelio);
            // 步骤 7：对当前观测几何做辐射传输（Command::runRT），随后输出。
            m_pCommand->runRT(modelio);
            nodeTiming.lap("observe");

    //        std::cout << "Success: " << kangle << std::endl;


                std::cout << "OBSERVATION\t"
                      << "    vza_" << std::to_string(angle.vza) << "    vaa_" << std::to_string(angle.vaa)
                      << "    sza_" << std::to_string(angle.sza) << "    saa_" << std::to_string(angle.saa) << std::endl;
                if (cruisePosition >= 0) {
                    const glm::vec3 position = modelio->uavposes[cruisePosition];
                    std::cout << "OBSERVATION\t航点 " << (cruisePosition + 1) << "/" << modelio->n_pos
                              << " X=" << position.x << " Y=" << position.y
                              << " H=" << position.z << std::endl;
                }

                // isImage 为真时写出影像 TIFF；outputTxt 总是追加统计行。
                // 单个观测写失败只警告，其余观测与节点照常（2026-12-05）。
                try {
                    if (modelio->isImage)
                    {
                        output(modelio,fileio,knode, kangle, cruisePosition);
                    }
                    outputTxt(modelio, fileio, kangle);
                } catch (const std::exception& error) {
                    ++productFailures;
                    std::cerr << "voxeleb: warning: node " << knode << " observation " << kangle
                              << " output failed (" << error.what() << "); continuing\n";
                }
                nodeTiming.lap("observationOutput");
            }
            // output(modelio,fileio,knode, kangle);
        }
        try {
            writeConvergenceDiagnostic(*modelio, convergenceDirectory, maximum, convergence);
        } catch (const std::exception& error) {
            ++productFailures;
            std::cerr << "voxeleb: warning: " << error.what() << "; continuing\n";
        }
        // 2026-12-16：control.voxelSensitivity（原产品已全部写出；失败只 warning）。
        if (sensitivityNode) {
            try {
                runSensitivity(modelio, fileio, knode, nodeSeconds);
            } catch (const std::exception& error) {
                std::cerr << "VOXEL_SENSITIVITY\twarning\tskipped: " << error.what() << std::endl;
            }
        }
        return true;
    });
    if (productFailures) {
        std::cerr << "voxeleb: " << productFailures << " output step(s) failed; the computed nodes were kept\n";
        std::cout << "PROGRESS\t100\t体元能量平衡计算完成，但有 " << productFailures << " 项输出未写出" << std::endl;
        return 1;
    }
    std::cout << "PROGRESS\t100\t体元能量平衡计算完成" << std::endl;
    return exitCode;
}



// 模块：释放资源。先 vkDeviceWaitIdle，再依次销毁缓冲、SBT、加速结构、描述符、管线、
//   命令对象、命令池与分配器。注意：函数末尾固定返回 false（见 return 处）。
bool Voxeleb::destroy(std::shared_ptr<VoxelebIO> & modelio){

    const VkResult waitIdleResult = vkDeviceWaitIdle(modelio->m_device);
    if (waitIdleResult != VK_SUCCESS) {
        std::cerr << "Voxeleb::destroy: vkDeviceWaitIdle failed, VkResult="
                  << static_cast<int>(waitIdleResult) << std::endl;
    }
    m_pBuffer->destroy(modelio);
    modelio->m_sbtWrapper.destroy();
    modelio->m_pAccelStruct->m_rtBuilder.destroy();

    m_pDescriptor->destroy(modelio);
    m_pPipeline->destroy(modelio);
    m_pCommand->destroy(modelio);

    modelio->m_genCmdBuf.deinit();
    modelio->m_pAlloc->deinit();
    
    return false;

}



// 模块：把当前观测角度的影像写成 TIFF。
// 输入：knode 时间节点，kangle 观测角度序号，kpos 航点序号（-1 为非巡航）。
// 步骤 1：检查影像尺寸/波段/角度序号合法，否则直接返回。
// 步骤 2：把 GPU 输出缓冲回读到主机（布局：波段主序，[band][y][x]，每波段 imageElements 个 float）。
// 步骤 3：逐像元选取源像元（正射投影时按 orthcorrect 的多项式映射，越界跳过）。
// 步骤 4：逐波段取值：天空像元且无有效信号 → 大气模型填天空值；其余 → 大气订正，
//   热红外且 isTemperature 时由辐亮度反演亮温（inversePlanckTemperature）。
// 步骤 5：写 TIFF（大气启用时后缀 _v_a，否则 _v）。
// 2026-12-15：设备缓冲 ↔ 主机（2026-12-30 起本文件的整段读回都走这里）。读回经 VirtualScreen::bufferToBuffer，
//   暂存缓冲优先主机缓存内存（readback.h）；写入经暂存缓冲复制，
//   前后加屏障：之前的着色器读写完成后才复制，复制完成后着色器才读。
void Voxeleb::downloadDeviceBuffer(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& source, void* destination,
                                   VkDeviceSize bytes)
{
    ReadbackBuffer staging(*modelio->m_pAlloc, bytes, "voxeleb/readback");
    m_pVirtual->bufferToBuffer(modelio, source, bytes, staging.buffer());
    std::memcpy(destination, staging.map(), static_cast<size_t>(bytes));
}

// 经主机可见暂存区同步更新设备缓冲，等待复制完成后释放暂存资源。
void Voxeleb::uploadDeviceBuffer(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& destination, const void* source,
                                 VkDeviceSize bytes)
{
    nvvk::Buffer staging = checkedBuffer(modelio->m_pAlloc->createBuffer(
        bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/soil_water_upload");
    void* mapped = checkedMap(modelio->m_pAlloc->map(staging), "voxeleb/soil_water_upload_map");
    std::memcpy(mapped, source, static_cast<size_t>(bytes));
    modelio->m_pAlloc->unmap(staging);
    nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
    vk::CommandBuffer command = pool.createCommandBuffer();
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(command, staging.buffer, destination.buffer, 1, &region);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
    pool.submitAndWait(command);
    modelio->m_pAlloc->destroy(staging);
}

// 2026-12-17：设备缓冲 [offset, offset + bytes) ↔ 主机（upload = true 写设备）。前后屏障同 uploadDeviceBuffer。
void Voxeleb::copyDeviceRange(std::shared_ptr<VoxelebIO>& modelio, const nvvk::Buffer& buffer, VkDeviceSize offset, void* host,
                              VkDeviceSize bytes, bool upload)
{
    if (bytes == 0) return;
    nvvk::Buffer staging = checkedBuffer(modelio->m_pAlloc->createBuffer(
        bytes, upload ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/sensitivity_range");
    try {
        if (upload) {
            void* mapped = checkedMap(modelio->m_pAlloc->map(staging), "voxeleb/sensitivity_range_map");
            std::memcpy(mapped, host, static_cast<size_t>(bytes));
            modelio->m_pAlloc->unmap(staging);
        }
        nvvk::CommandPool pool(modelio->m_device, modelio->m_queueIndex);
        vk::CommandBuffer command = pool.createCommandBuffer();
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
        const VkBufferCopy region = upload ? VkBufferCopy{0, offset, bytes} : VkBufferCopy{offset, 0, bytes};
        if (upload) vkCmdCopyBuffer(command, staging.buffer, buffer.buffer, 1, &region);
        else vkCmdCopyBuffer(command, buffer.buffer, staging.buffer, 1, &region);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &after, 0, nullptr, 0, nullptr);
        pool.submitAndWait(command);
        if (!upload) {
            void* mapped = checkedMap(modelio->m_pAlloc->map(staging), "voxeleb/sensitivity_range_map");
            std::memcpy(host, mapped, static_cast<size_t>(bytes));
            modelio->m_pAlloc->unmap(staging);
        }
    } catch (...) {
        modelio->m_pAlloc->destroy(staging);
        throw;
    }
    modelio->m_pAlloc->destroy(staging);
}

// 2026-12-16：control.voxelSensitivity 的状态快照（restore = false 读回，true 写回）。只含会被耦合迭代、短波重算或
//   updateTp 改写的逐体元缓冲；温度历史（TLAST、土壤记忆）是 runEB 提交前（上一节点）的值。
// 2026-12-17：另含 Rads 缓冲的光学成像多次散射环境区（土壤组重算短波会改写，成像读它；原先未快照，后面的组在扰动后的
//   环境项上成像，结果依赖组顺序）。Rads 的方向场在每次 diffuseTIR / 短波重算时整体重写，天空透过率缓存只在同一次短波
//   重算内使用，均无需快照；m_pSurfLBuffer 未创建（buffer.cpp 已注释），不涉及。
void Voxeleb::sensitivitySnapshot(std::shared_ptr<VoxelebIO>& modelio, bool restore)
{
    auto& s = m_sensitivity;
    auto& voxel = *modelio->m_voxelio;
    const size_t n = static_cast<size_t>(std::max(modelio->n_voxel, 0));
    bool memoryUsed = false;
    for (const SoilSet& soil : modelio->m_meshio->soilsets) memoryUsed = memoryUsed || (soil.method == 1 && soil.inertiaHistory == 1);
    // 按快照方向在主机数组和设备缓冲间传输指定数量的元素。
    const auto move = [&](auto& host, const std::shared_ptr<nvvk::Buffer>& buffer, size_t count) {
        if (!buffer) return;
        const VkDeviceSize bytes = count * sizeof(host.front());
        if (restore) {
            if (host.size() == count && count) uploadDeviceBuffer(modelio, *buffer, host.data(), bytes);
        } else {
            host.resize(count);
            if (count) downloadDeviceBuffer(modelio, *buffer, host.data(), bytes);
        }
    };
    if (!restore) s = SensitivitySnapshot{};
    move(s.tempe, voxel.m_pTempeBuffer, n);
    move(s.tlast, voxel.m_pTLASTBuffer, n * static_cast<size_t>(TLAST_STRIDE) + modelio->wallHistoryTail);
    move(s.memory, voxel.m_pSoilMemoryBuffer, memoryUsed ? n * static_cast<size_t>(SOIL_MEMORY_MODES) : 1U);
    move(s.air, voxel.m_pAirBuffer, n);
    move(s.rss, voxel.m_pRssBuffer, n);
    move(s.raa, voxel.m_pRaaBuffer, n);
    move(s.flux, voxel.m_pFluxBuffer, n);
    move(s.netRad, voxel.m_pNetRadBuffer, n);
    move(s.pnet, voxel.m_pPnetBuffer, n);
    move(s.dir, voxel.m_pDirBuffer, n);
    if (voxel.m_pRadsBuffer && voxel.m_pRadsBuffer->buffer && modelio->setting.imageEnvironment != 0 && n) {
        // 布局同 command.cpp clearShortwaveFields / buffer.cpp（环境区在 1.5×DIFFUSENUM×体元数个 VoxelRad 之后）。
        const VkDeviceSize layoutVoxels = static_cast<VkDeviceSize>(voxelflags::testRadianceVoxels(modelio->n_voxel));
        const VkDeviceSize offset = layoutVoxels * DIFFUSENUM * 3 / 2 * sizeof(VoxelRad);
        const VkDeviceSize floats = layoutVoxels * static_cast<VkDeviceSize>(std::max(modelio->n_wave, 0));
        const VkDeviceSize bytes = (floats + 1) / 2 * sizeof(VoxelRad);
        if (restore) {
            if (s.environment.size() == bytes && s.environmentOffset == offset)
                copyDeviceRange(modelio, *voxel.m_pRadsBuffer, offset, s.environment.data(), bytes, true);
        } else {
            s.environment.resize(static_cast<size_t>(bytes));
            s.environmentOffset = offset;
            copyDeviceRange(modelio, *voxel.m_pRadsBuffer, offset, s.environment.data(), bytes, false);
        }
    }
    if (restore) modelio->voxelSpectralRows = s.spectralRows;
    else { s.spectralRows = modelio->voxelSpectralRows; s.valid = true; }
}

// 2026-12-16：control.voxelSensitivity（voxel_sensitivity.h 文件头）。每组：恢复快照 → 施加扰动（气象 / 逐体元 Vcmax 倍数 /
//   逐体元含水量与逐列 BSM 光谱行）→（土壤且逐列光谱可用时）重算短波 → 固定 K 次热启动迭代 → 各视角成像（不写原产品）→
//   撤销扰动；两侧完成后写 sensitivity/<组名>_<原影像名>。全部完成后恢复快照并重新提交温度历史。
// 2026-12-17：每次求解前把太阳 / 传感器几何恢复到角度 0（与节点主流程 updateAngle(modelio, 0) 相同，用未扰动气象求太阳位置）；
//   多视角时上一侧成像留下的是最后一个视角的光源。土壤组两侧含水量取到 BSM 光谱变体格点、分母用实际 ln(θ₊/θ₋)
//   （voxel_sensitivity.h moistureSteps）。恢复 / 重新提交历史失败时 index.json 照写（stateRestored = false）。
void Voxeleb::runSensitivity(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode, double nodeSeconds)
{
    namespace vs = histream::voxeleb::sensitivity;
    const auto& settings = fileio->m_pVoxelebXml->settingxml;
    std::vector<std::string> warnings = settings.voxelSensitivityWarnings;
    std::vector<vs::Record> records;
    const int iterations = settings.voxelSensitivityIterations;
    if (!m_sensitivity.valid) {
        // 2026-12-17：仍写 index.json（全部组 failed），下游不会把缺失影像当作未配置。
        for (const auto& group : settings.voxelSensitivityGroups) {
            vs::Record record;
            record.name = group.name;
            record.parameter = vs::parameterName(group.parameter);
            record.step = group.step;
            record.status = "failed";
            record.message = "no converged-state snapshot";
            records.push_back(record);
        }
        warnings.push_back("voxelSensitivity：过境节点没有收敛态快照，全部组跳过");
        for (const auto& w : warnings) std::cerr << "VOXEL_SENSITIVITY\twarning\t" << w << std::endl;
        vs::writeIndex(modelio->projectDir, "vulkan", knode, modelio->meteo.t, iterations, nodeSeconds, records, warnings);
        return;
    }
    const size_t count = static_cast<size_t>(modelio->n_voxel);
    // 2026-12-17：n_voxel 与 voxellinks.size() 由场景构建逐个同步递增（scene.cpp），按理恒等；不等时只用两者较小者并 warning。
    const size_t linked = std::min(count, modelio->m_voxelio->voxellinks.size());
    if (linked != count || linked != modelio->m_voxelio->voxellinks.size())
        warnings.push_back("voxelSensitivity：体元数 n_voxel = " + std::to_string(count) + " 与 voxellinks = " +
                           std::to_string(modelio->m_voxelio->voxellinks.size()) + " 不一致，只扰动前 " + std::to_string(linked) + " 个");
    const auto& background = fileio->m_pVoxelebXml->scenexml.background;
    const Meteo original = m_stableMeteos.at(static_cast<size_t>(knode));
    const int observationCount = modelio->isUAVTrave ? 1 : modelio->n_angle;
    const int cruisePosition = modelio->isUAVTrave && modelio->n_pos > 0
        ? (knode - modelio->startTimeNode) % modelio->n_pos : -1;
    const auto names = voxelebBandNames(modelio->waves, modelio->isTemperature);
    const std::string suffix = fileio->m_pVoxelebXml->atmospherexml.enabled ? "_v_a" : "_v";
    // 2026-12-17：runShortwave 改写的主机端统计（散射诊断已在节点内写出；恢复为节点收敛时的值）。
    const auto savedSolarStats = modelio->solarStats;
    const double savedSolarBeam = modelio->solarBeamIrradiance;
    // 将选择掩膜转换为逐体元 Vcmax 缩放表并上传设备。
    const auto uploadScales = [&](const std::vector<unsigned char>* selected, float value) {
        if (!modelio->m_pVcmaxScaleBuffer || count == 0) return;
        std::vector<float> scales(count, 1.0f);
        if (selected) for (size_t i = 0; i < linked && i < selected->size(); ++i) if ((*selected)[i]) scales[i] = value;
        uploadDeviceBuffer(modelio, *modelio->m_pVcmaxScaleBuffer, scales.data(), count * sizeof(float));
    };
    // 替换当前节点的主机气象副本并同步刷新设备气象参数。
    const auto setMeteo = [&](const Meteo& value) {
        m_stableMeteos[static_cast<size_t>(knode)] = value;
        updateMeteo(modelio, knode);
    };
    // 求解几何：与节点主流程（runEB 之前）相同，角度 0 的太阳位置与光源（此时 modelio->meteo 为未扰动气象）。
    const auto solveGeometry = [&]() {
        if (!modelio->angles.empty()) m_pGeometry->updateAngle(modelio, 0);
    };
    for (const auto& group : settings.voxelSensitivityGroups) {
        vs::Record record;
        record.name = group.name;
        record.parameter = vs::parameterName(group.parameter);
        record.step = group.step;
        const auto begin = std::chrono::steady_clock::now();
        try {
            const auto selected = vs::voxelSelection(group, *modelio, background, warnings);
            if (selected.empty()) {
                record.status = "skipped";
                records.push_back(record);
                continue;
            }
            record.voxels = static_cast<size_t>(std::count(selected.begin(), selected.end(), 1));
            // 2026-12-17：土壤组两侧含水量（格点化）与实际步长。
            vs::MoistureSteps steps;
            if (group.parameter == 0) {
                const float base = vs::materialMoisture(*modelio);
                std::vector<float> theta(linked, -1.0f);
                for (size_t i = 0; i < linked && i < m_sensitivity.air.size(); ++i)
                    theta[i] = m_sensitivity.air[i].soilMoisture >= 0.0f ? m_sensitivity.air[i].soilMoisture : base;
                const auto* table = m_soilSpectra && m_soilSpectra->active() ? m_soilSpectra.get() : nullptr;
                steps = vs::moistureSteps(selected, theta, group.step, table);
                record.setMoisture(steps);
                if (steps.unchanged)
                    warnings.push_back("voxelSensitivity 组 " + group.name + "：" + std::to_string(steps.unchanged) +
                                       " 个选中土壤体元含水量 ≤ 0 或量化后两侧相同，未扰动");
                if (steps.perturbed == 0) {
                    record.status = "skipped";
                    record.message = "soil moisture identical on both sides after quantization (step " +
                                     std::to_string(steps.quantum) + ")";
                    warnings.push_back("voxelSensitivity 组 " + group.name + "：两侧含水量量化后相同（Δ = 0），已跳过；请增大 step");
                    records.push_back(record);
                    continue;
                }
            }
            const double denominatorStep = group.parameter == 0 ? record.effectiveStep : group.step;
            std::vector<std::vector<float>> images[2];
            for (int side = 0; side < 2; ++side) {
                const double sign = side == 0 ? 1.0 : -1.0;
                sensitivitySnapshot(modelio, true);
                solveGeometry();
                Meteo perturbed = original;
                if (group.parameter == 2) perturbed.Ta = static_cast<float>(original.Ta + sign * group.step);
                if (group.parameter == 3) perturbed.u = static_cast<float>(original.u * (1.0 + sign * group.step));
                if (group.parameter == 2 || group.parameter == 3) setMeteo(perturbed);
                if (group.parameter == 1) uploadScales(&selected, static_cast<float>(1.0 + sign * group.step));
                bool shortwave = false;
                if (group.parameter == 0) {
                    auto airs = m_sensitivity.air;
                    std::vector<float> moisture(modelio->m_voxelio->voxellinks.size(), -1.0f);
                    for (size_t i = 0; i < linked && i < airs.size() && i < steps.active.size(); ++i) {
                        if (!steps.active[i]) continue;
                        moisture[i] = side == 0 ? steps.plus[i] : steps.minus[i];
                        airs[i].soilMoisture = moisture[i];
                    }
                    if (m_soilSpectra && m_soilSpectra->active()) {
                        std::vector<int> rows;
                        const bool changed = histream::water_optics::assignSoilRows(*m_soilSpectra, *fileio, *modelio, moisture, rows);
                        auto merged = m_sensitivity.spectralRows;
                        merged.resize(moisture.size(), -1);
                        for (size_t i = 0; i < linked && i < rows.size() && i < steps.active.size(); ++i)
                            if (steps.active[i]) merged[i] = rows[i];
                        for (size_t i = 0; i < linked && i < airs.size() && i < merged.size(); ++i) airs[i].soilSpectrum = merged[i] + 1;
                        modelio->voxelSpectralRows = merged;
                        const auto& mesh = *modelio->m_meshio;
                        if (changed && mesh.m_pBufferSpectral && !mesh.spectrals.empty())
                            uploadDeviceBuffer(modelio, *mesh.m_pBufferSpectral, mesh.spectrals.data(), mesh.spectrals.size() * sizeof(mesh.spectrals.front()));
                        if (changed && mesh.m_pFixedSpectralBuffer && !mesh.fixedSpectrals.empty())
                            uploadDeviceBuffer(modelio, *mesh.m_pFixedSpectralBuffer, mesh.fixedSpectrals.data(),
                                               mesh.fixedSpectrals.size() * sizeof(mesh.fixedSpectrals.front()));
                        shortwave = true;
                        record.spectraRecomputed = true;
                    }
                    uploadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), airs.size() * sizeof(VoxelAir));
                }
                if (shortwave) {
                    m_pCommand->runShortwave(modelio, false);
                }
                m_pCommand->runEnergyFixed(modelio, iterations);
                images[side].resize(static_cast<size_t>(observationCount));
                for (int kangle = 0; kangle < observationCount; ++kangle) {
                    modelio->k_angle = kangle;
                    if (cruisePosition >= 0) {
                        modelio->k_pos = cruisePosition;
                        m_pGeometry->updateSensorPos(modelio, cruisePosition);
                    } else {
                        m_pGeometry->updateAngle(modelio, kangle);
                    }
                    m_pCommand->runRT(modelio);
                    output(modelio, fileio, knode, kangle, cruisePosition, &images[side][static_cast<size_t>(kangle)]);
                }
                if (group.parameter == 2 || group.parameter == 3) setMeteo(original);
                if (group.parameter == 1) uploadScales(nullptr, 1.0f);
            }
            for (int kangle = 0; kangle < observationCount; ++kangle) {
                const auto& plus = images[0][static_cast<size_t>(kangle)];
                const auto& minus = images[1][static_cast<size_t>(kangle)];
                if (plus.empty() || minus.empty()) continue;
                const auto d = vs::derivative(plus, minus, denominatorStep);
                record.files.push_back(vs::writeImage(*fileio, modelio->projectDir, group.name, d, modelio->imageSize.x,
                    modelio->imageSize.y, modelio->n_wave, modelio->angles[static_cast<size_t>(kangle)], modelio->meteo.t,
                    suffix, cruisePosition, names));
            }
        } catch (const std::exception& error) {
            record.status = "failed";
            record.message = error.what();
            warnings.push_back("voxelSensitivity 组 " + group.name + " 失败（" + error.what() + "），已跳过");
            try { setMeteo(original); uploadScales(nullptr, 1.0f); } catch (...) {}
        }
        record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::cout << "VOXEL_SENSITIVITY\tgroup=" << record.name << "\tparameter=" << record.parameter << "\tstep=" << record.step
                  << "\tvoxels=" << record.voxels << "\titerations=" << iterations << "\tseconds=" << record.seconds
                  << "\tstatus=" << record.status << std::endl;
        records.push_back(record);
    }
    // 恢复：快照（收敛态 + 上一节点历史 + 成像环境项，2026-12-17 起不再重算短波）→ 角度 0 几何 → 重新提交温度历史 →
    //   几何回到节点主流程最后一次观测的状态（与未配置时运行结束的 GPU 状态相同）。失败只标注，index.json 照写。
    bool restored = true;
    try {
        setMeteo(original);
        uploadScales(nullptr, 1.0f);
        sensitivitySnapshot(modelio, true);
        modelio->solarStats = savedSolarStats;
        modelio->solarBeamIrradiance = savedSolarBeam;
        solveGeometry();
        m_pCommand->commitHistory(modelio);
        if (observationCount > 0) {
            modelio->k_angle = observationCount - 1;
            if (cruisePosition >= 0) m_pGeometry->updateSensorPos(modelio, cruisePosition);
            else m_pGeometry->updateAngle(modelio, observationCount - 1);
        }
    } catch (const std::exception& error) {
        restored = false;
        warnings.push_back(std::string("voxelSensitivity：恢复收敛态 / 重新提交温度历史失败（") + error.what() +
                           "）；原产品已写出不受影响，运行结束时的引擎状态可能与未配置时不同");
    }
    for (const auto& w : warnings) std::cerr << "VOXEL_SENSITIVITY\twarning\t" << w << std::endl;
    histream::voxeleb::sensitivity::writeIndex(modelio->projectDir, "vulkan", knode, modelio->meteo.t, iterations, nodeSeconds,
                                                records, warnings, restored);
}

// 2026-12-15：GPU 逐体元土壤水柱的建立。与原生 CPU 同一入口（CpuWaterInput::read）、同一模块（VoxelWaterField）。
//   地形经验场（terrainEnvironment.soilEnabled）由 buffer.cpp 写在 voxelAirs.soilMoisture，这里读回作表层初值。
//   与 CPU 同一饱和含水量：CPU 的 Sellers rss / Johansen 用水柱配置的 saturation，GPU 着色器读 soilSets.SatWater，
//   因此把土壤材质的 SatWater 设为该值后重传（只在启用水量平衡时）。
void Voxeleb::setupSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio)
{
    m_water.reset();
    m_waterOptical = false;
    // 2026-12-15：配置已在 upload 末尾读过（reserveSoilSpectra），这里不再重复读取与提示。
    const auto water = m_waterInput ? *m_waterInput
        : histream::voxeleb::CpuWaterInput::read(false, fileio->m_pVoxelebXml->scenexml.soilWaterJson);
    if (!water.enabled) return;
    try {
        if (!modelio->m_voxelio->m_pAirBuffer || modelio->n_voxel <= 0)
            throw std::runtime_error("missing voxel air buffer");
        const auto& links = modelio->m_voxelio->voxellinks;
        std::vector<float> prescribed;
        if (modelio->surfaceRasters && modelio->surfaceRasters->soil()) {
            // 缓冲中的栅格已按背景材质截断，只适合固定含水量回退。水柱与 CPU 一样从原栅格取初值。
            const double start = histream::surface_raster::nodeTime(*modelio, modelio->startTimeNode);
            prescribed = modelio->surfaceRasters->soilMoisture(start, links, modelio->m_instanceio->instanceLinks,
                                                               modelio->m_meshio->meshLinks, nullptr);
            for (auto& theta : prescribed) theta = (std::min)(theta, float(water.config.saturation));
        }
        if (modelio->terrainEnvironment.soilEnabled) {
            // 仅无栅格覆盖的体元回退到地形经验场。
            const size_t count = static_cast<size_t>(modelio->n_voxel);
            std::vector<VoxelAir> airs(count);
            downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
            if (prescribed.empty()) prescribed.resize(links.size(), -1.0f);
            for (size_t i = 0; i < count && i < prescribed.size(); ++i)
                if (prescribed[i] < 0.0f) prescribed[i] = airs[i].soilMoisture;
        }
        auto field = std::make_shared<histream::voxeleb::VoxelWaterField>(water, *fileio, *modelio, "vulkan",
                                                                          prescribed.empty() ? nullptr : &prescribed);
        auto& soils = modelio->m_meshio->soilsets;
        bool changed = false;
        for (const auto& mesh : modelio->m_meshio->meshLinks) {
            if (mesh.type != static_cast<int>(Type::SOIL) || mesh.bioId < 0 || static_cast<size_t>(mesh.bioId) >= soils.size()) continue;
            auto& saturation = soils[mesh.bioId].SatWater;
            if (saturation != static_cast<float>(water.config.saturation)) {
                saturation = static_cast<float>(water.config.saturation);
                changed = true;
            }
        }
        if (changed && modelio->m_meshio->m_pSoilSetBuffer)
            uploadDeviceBuffer(modelio, *modelio->m_meshio->m_pSoilSetBuffer, soils.data(),
                               soils.size() * sizeof(soils.front()));
        m_water = field;
    } catch (const std::exception& error) {
        std::cerr << "VOXEL_WATER\tfallback\tfixed moisture (Vulkan): " << error.what() << std::endl;
        m_water.reset();
    }
}

// 2026-12-15：三维栅格参数的土壤含水量（见 voxeleb.h）。失败只警告，保留已写入的含水量继续计算。
void Voxeleb::beginSurfaceRasters(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode)
{
    const auto rasters = modelio->surfaceRasters;
    if (!rasters) return;
    const bool soil = rasters->soil();
    if (m_rasterSoilDone && !(soil && rasters->soilTimeVarying() && !m_water)) return;
    try {
        const double time = histream::surface_raster::nodeTime(*modelio, knode);
        const auto& links = modelio->m_voxelio->voxellinks;
        const auto& meshes = modelio->m_meshio->meshLinks;
        std::vector<float> moisture;
        if (soil) moisture = rasters->soilMoisture(time, links, modelio->m_instanceio->instanceLinks, meshes, &modelio->m_meshio->soilsets);
        if (soil && !m_water && modelio->m_voxelio->m_pAirBuffer && modelio->n_voxel > 0) {
            const size_t count = static_cast<size_t>(modelio->n_voxel);
            std::vector<VoxelAir> airs(count);
            downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
            for (size_t i = 0; i < count && i < moisture.size(); ++i)
                if (moisture[i] >= 0.0f) airs[i].soilMoisture = moisture[i];
            // 逐列 BSM 土壤光谱变体（与 soilWater per-column 同一变体表、同一函数）；新解析的行随光谱表重传。
            if (m_soilSpectra) {
                const bool changed = histream::water_optics::assignSoilRows(*m_soilSpectra, *fileio, *modelio, moisture,
                                                                            modelio->voxelSpectralRows);
                for (size_t i = 0; i < count; ++i)
                    airs[i].soilSpectrum = i < modelio->voxelSpectralRows.size() ? modelio->voxelSpectralRows[i] + 1 : 0;
                const auto& mesh = *modelio->m_meshio;
                if (changed && mesh.m_pBufferSpectral && !mesh.spectrals.empty())
                    uploadDeviceBuffer(modelio, *mesh.m_pBufferSpectral, mesh.spectrals.data(), mesh.spectrals.size() * sizeof(mesh.spectrals.front()));
                if (changed && mesh.m_pFixedSpectralBuffer && !mesh.fixedSpectrals.empty())
                    uploadDeviceBuffer(modelio, *mesh.m_pFixedSpectralBuffer, mesh.fixedSpectrals.data(),
                                       mesh.fixedSpectrals.size() * sizeof(mesh.fixedSpectrals.front()));
            }
            uploadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
        }
        if (!m_rasterSoilDone) {
            float fallback = 0.25f;
            const auto& soils = modelio->m_meshio->soilsets;
            if (!meshes.empty() && meshes[0].bioId >= 0 && size_t(meshes[0].bioId) < soils.size())
                fallback = soils[meshes[0].bioId].smc;
            rasters->writeProducts(modelio->projectDir, time, soil ? &moisture : nullptr, fallback, links,
                                   modelio->m_instanceio->instanceLinks, meshes, m_water ? "vulkan+soilWater" : "vulkan");
        }
    } catch (const std::exception& error) {
        rasters->warn(std::string("Vulkan 三维栅格参数写入失败（") + error.what() + "），保留已写入的含水量");
    }
    m_rasterSoilDone = true;
}

// 2026-12-15：节点开始前（EB 迭代之外）：逐柱入渗/排水 → BSM 光谱（全场平均表层含水量，重传光谱表）→
//   逐体元写 voxelAirs.soilMoisture（土壤体元，本柱表层含水量；着色器 localSoilMoisture 自动用于 Sellers rss
//   与 Johansen 热性质）、waterLimit（土壤蒸发 / 叶片蒸腾上限）、rootStress（叶片根系胁迫）。
void Voxeleb::beginSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode)
{
    m_waterOptical = false;
    if (!m_water) return;
    try {
        const double surface = m_water->begin(knode, modelio->meteo.dTime);
        // 2026-12-15：土壤光谱按 soilSpectrum（per-column：逐列 BSM 变体行，新解析的行随光谱表重传；field-mean：原行为）。
        m_waterOptical = m_water->updateOptics(*fileio, *modelio, surface, m_soilSpectra.get());
        if (m_waterOptical) {
            const auto& mesh = *modelio->m_meshio;
            if (mesh.m_pBufferSpectral && !mesh.spectrals.empty())
                uploadDeviceBuffer(modelio, *mesh.m_pBufferSpectral, mesh.spectrals.data(), mesh.spectrals.size() * sizeof(mesh.spectrals.front()));
            if (mesh.m_pFixedSpectralBuffer && !mesh.fixedSpectrals.empty())
                uploadDeviceBuffer(modelio, *mesh.m_pFixedSpectralBuffer, mesh.fixedSpectrals.data(),
                                   mesh.fixedSpectrals.size() * sizeof(mesh.fixedSpectrals.front()));
        }
        const size_t count = static_cast<size_t>(modelio->n_voxel);
        std::vector<VoxelAir> airs(count);
        downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
        for (size_t i = 0; i < count; ++i) {
            const float moisture = m_water->voxelSurface(i);
            if (moisture >= 0.0f) airs[i].soilMoisture = moisture;
            airs[i].waterLimit = m_water->voxelWaterLimit(i);
            airs[i].rootStress = m_water->voxelRootStress(i);
            airs[i].soilSpectrum = m_water->voxelSpectralRow(i) + 1;  // 2026-12-15：0 = 网格光谱
            // 2026-12-15：积水（土壤：有积水为 1，着色器令 rss = 0）与湿叶（叶片 fwet、湿叶供水上限）；未启用为 -1。
            airs[i].wetFraction = m_water->voxelWetFraction(i);
            airs[i].wetLimit = m_water->voxelWetLimit(i);
            airs[i].wetLatent[0] = airs[i].wetLatent[1] = 0.0f;
        }
        if (m_water->perColumnSpectra()) m_waterOptical = true;  // 诊断 bsmUpdated：逐列光谱已生效
        uploadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
    } catch (const std::exception& error) {
        std::cerr << "VOXEL_WATER\tfallback\tnode=" << knode << "\tVulkan soil water feedback failed (" << error.what()
                  << "); fixed moisture from here on" << std::endl;
        m_water.reset();
        try {
            const size_t count = static_cast<size_t>(modelio->n_voxel);
            std::vector<VoxelAir> airs(count);
            downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
            for (auto& air : airs) {  // 2026-12-15
                air.waterLimit = air.rootStress = air.wetFraction = air.wetLimit = -1.0f;
                air.soilSpectrum = 0;
            }
            modelio->voxelSpectralRows.clear();
            uploadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
        } catch (...) {}
    }
}

// 2026-12-15：节点末读回逐体元温度、受光比例与潜热（与 outputVoxel 同一缓冲），逐柱回扣蒸发/蒸腾/露水。
void Voxeleb::finishSoilWater(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int knode)
{
    if (!m_water) return;
    try {
        const size_t count = static_cast<size_t>(modelio->n_voxel);
        std::vector<VoxelTempe> tempes(count);
        std::vector<VoxelDir> dirs(count);
        std::vector<VoxelHeatflux> flux(count);
        downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pTempeBuffer, tempes.data(), count * sizeof(VoxelTempe));
        downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pDirBuffer, dirs.data(), count * sizeof(VoxelDir));
        downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pFluxBuffer, flux.data(), count * sizeof(VoxelHeatflux));
        // 2026-12-15：湿叶部分潜热（evapo.comp 写在 voxelAirs.wetLatent，[0] 背阴、[1] 向阳）。
        std::vector<VoxelAir> airs(count);
        downloadDeviceBuffer(modelio, *modelio->m_voxelio->m_pAirBuffer, airs.data(), count * sizeof(VoxelAir));
        // 仅保留有限非负的总同化量，异常值按零计入水量诊断。
        const auto gross = [](float x) { return std::isfinite(x) && x >= 0.0f ? x : 0.0f; };  // 缺测 GPP 不计
        m_water->finish(knode, *fileio, *modelio, modelio->meteo.dTime, [&](size_t i) {
            histream::voxeleb::VoxelWaterSample s{};
            if (i >= count) { s.rejected = true; return s; }
            s = {tempes[i].sunlit, tempes[i].shaded, dirs[i].solar, flux[i].LEsunlit, flux[i].LEshaded,
                 gross(flux[i].GPPsunlit), gross(flux[i].GPPshaded), tempes[i].retainedPreviousState != 0,
                 airs[i].wetFraction > 0.0f ? airs[i].wetLatent[1] : 0.0f, airs[i].wetFraction > 0.0f ? airs[i].wetLatent[0] : 0.0f};
            return s;
        }, m_waterOptical);
    } catch (const std::exception& error) {
        std::cerr << "VOXEL_WATER\twarning\tnode=" << knode << "\tVulkan soil water readback failed (" << error.what()
                  << "); columns not advanced this node" << std::endl;
    }
}

// 作用：从 GPU 读回体元当前的受光/阴影温度、受光比例与土壤水分（体元微波与毫米波雷达用）。
// 缓冲不存在时输出空向量；读回失败抛异常（由调用方降级为 warning）。
void Voxeleb::downloadVoxelState(std::shared_ptr<VoxelebIO>& modelio, std::vector<histream::mw3d::VoxelTempState>& temps,
                                 std::vector<float>& soilMoisture)
{
    temps.clear();
    soilMoisture.clear();
    if (!modelio || modelio->n_voxel <= 0 || !modelio->m_voxelio ||
        !modelio->m_voxelio->m_pTempeBuffer || !modelio->m_voxelio->m_pDirBuffer) return;
    const size_t voxelCount = static_cast<size_t>(modelio->n_voxel);
    // 封装当前场景的设备读回，按指定字节数填入主机数组。
    const auto downloadBuf = [&](const nvvk::Buffer& src, void* dst, VkDeviceSize bytes) {
        downloadDeviceBuffer(modelio, src, dst, bytes);
    };
    std::vector<VoxelTempe> tempes(voxelCount);
    std::vector<VoxelDir> dirs(voxelCount);
    downloadBuf(*modelio->m_voxelio->m_pTempeBuffer, tempes.data(), voxelCount * sizeof(VoxelTempe));
    downloadBuf(*modelio->m_voxelio->m_pDirBuffer, dirs.data(), voxelCount * sizeof(VoxelDir));
    temps.resize(voxelCount);
    for (size_t i = 0; i < voxelCount; ++i) temps[i] = {tempes[i].sunlit, tempes[i].shaded, dirs[i].solar};
    if (modelio->m_voxelio->m_pAirBuffer) {
        std::vector<VoxelAir> airs(voxelCount);
        downloadBuf(*modelio->m_voxelio->m_pAirBuffer, airs.data(), voxelCount * sizeof(VoxelAir));
        soilMoisture.resize(voxelCount, -1.0f);
        for (size_t i = 0; i < voxelCount; ++i) soilMoisture[i] = airs[i].soilMoisture;
    }
}

// 汇集当前视角影像，按传感器设置执行大气处理、产品转换与写出。
void Voxeleb::output(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio, int knode, int kangle, int kpos,
                     std::vector<float>* capture) {
    const int width = modelio->imageSize.x;
    const int height = modelio->imageSize.y;
    const int nWave = modelio->n_wave;
    if (width <= 0 || height <= 0 || nWave <= 0
        || kangle < 0 || static_cast<size_t>(kangle) >= modelio->angles.size()) {
        return;
    }

    const size_t imageElements = static_cast<size_t>(width) * height;
    const size_t totalElements = imageElements * nWave;
    const VkDeviceSize bufferSize = totalElements * sizeof(float);
    std::vector<float> sourceData(totalElements);
    downloadDeviceBuffer(modelio, *(modelio->m_virtualio->m_pBufferStorage), sourceData.data(), bufferSize);

    Angle angle = modelio->angles[kangle];
    const bool perspective = fileio->m_pVoxelebXml->sensorxml.projection == Projection::PERSPECTIVE;
    const float sensorHeight = kpos >= 0 && kpos < static_cast<int>(modelio->uavposes.size())
        ? modelio->uavposes[kpos].z : fileio->m_pVoxelebXml->sensorxml.position.z;
    std::vector<float> outputData(totalElements, 0.0f);
    const bool observerCapture = stream_engine::environment("STREAM_ENGINE_OBSERVER_MANIFEST") != nullptr;
    std::vector<unsigned char> surfaceMask(observerCapture ? imageElements : 0, 0);
    Eigen::VectorXd cx;
    Eigen::VectorXd cy;
    // 正射投影：cx、cy 为 4 个系数，源像元 ii = cx0·i + cx1·j + cx2·i·j + cx3（取整），jj 同理。
    if (!perspective) m_pGeometry->orthcorrect(modelio, angle.vza, angle.vaa, cx, cy);

    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            const size_t destination = static_cast<size_t>(j) * width + i;
            size_t source = destination;
            if (!perspective) {
                const int ii = static_cast<int>(i * cx[0] + j * cx[1] + i * j * cx[2] + cx[3]);
                const int jj = static_cast<int>(i * cy[0] + j * cy[1] + i * j * cy[2] + cy[3]);
                if (ii < 0 || ii >= width || jj < 0 || jj >= height) continue;
                source = static_cast<size_t>(jj) * width + ii;
            }
            // 透视投影下，对朝上的像元射线求其与世界 +Y 轴的夹角（度）。
            float skyZenith = 0.0f;
            const bool isSkyPixel = perspective && atmosphereSkyPixelZenith(
                i, j, width, height,
                fileio->m_pVoxelebXml->sensorxml.sensorFov,
                angle.vza, angle.vaa, skyZenith);
            // A dark optical sample can be a real surface (especially at night).
            // A thermal hit rules out sky even if its optical radiance is zero.
            bool thermalSurfaceHit = false;
            for (int band = 0; band < nWave; ++band) {
                const float signal = sourceData[static_cast<size_t>(band) * imageElements + source];
                if (!isOpticalWavelength(modelio->waves[band]) && std::isfinite(signal) && signal > 0.0f)
                    thermalSurfaceHit = true;
            }
            if (observerCapture) surfaceMask[destination] = thermalSurfaceHit ? 1 : 0;
            for (int band = 0; band < nWave; ++band) {
                const size_t bandOffset = static_cast<size_t>(band) * imageElements;
                const float sourceValue = sourceData[bandOffset + source];
                float value = sourceValue;
                // 天空像元且源值无效或为 0：用大气模型填值；光学波段在夜间（Rin ≤ 0.5）置 0。
                if ((!std::isfinite(sourceValue) || sourceValue == 0.0f) && isSkyPixel && !thermalSurfaceHit) {
                    // 2026-12-08 公式统一（规范 §1.11）：天空温度用与能量平衡同一 Rli 推出的 (Rli/σ)^¼（Rli 无效时用工程值）。
                    const float skyTemperatureForImage = modelio->meteo.Rli > 0.0f && std::isfinite(modelio->meteo.Rli)
                        ? static_cast<float>(stream::unified::skyTemperature(double(modelio->meteo.Rli)))
                        : fileio->m_pVoxelebXml->lightxml.skyTemperature;
                    value = atmosphereSkyOutputValue(
                        fileio->m_pVoxelebXml->atmospherexml,
                        modelio->waves[band], sensorHeight, skyZenith,
                        modelio->isTemperature,
                        skyTemperatureForImage,
                        modelio->skyAngularModel,  // 2026-12-09 方法选项（决定 #5）
                        modelio->meteo.Ta + 273.15f);
                    if (isOpticalWavelength(modelio->waves[band]) && modelio->meteo.Rin <= 0.5f)
                        value = 0.0f;
                } else {
                    value = atmosphereCorrectOutputValue(
                        sourceValue, fileio->m_pVoxelebXml->atmospherexml,
                        modelio->waves[band], sensorHeight, angle.vza, false);
                    if (modelio->isTemperature && !isOpticalWavelength(modelio->waves[band]) && value > 0.0f)
                        value = inversePlanckTemperature(modelio->waves[band], value);
                }
                if (value != 0.0f) outputData[bandOffset + destination] = value;
            }
        }
    }
    if (capture) {  // 2026-12-16：control.voxelSensitivity 只取影像
        *capture = std::move(outputData);
        return;
    }

    // 观测器模式下额外保存热红外有信号的“地表命中”掩膜（每像元 1 字节）。
    if (observerCapture) {
        const auto path = std::filesystem::path(modelio->projectDir) /
            ("surface_mask_P=" + std::to_string(kpos) + ".bin");
        std::ofstream mask(path, std::ios::binary | std::ios::trunc);
        mask.write(reinterpret_cast<const char*>(surfaceMask.data()),
                   static_cast<std::streamsize>(surfaceMask.size()));
        if (!mask) throw std::runtime_error("Cannot save observer surface-hit mask");
    }
    const float time = modelio->meteo.t;
    if (!fileio->writeTIFData(
        modelio->projectDir, outputData.data(), width, height, nWave, angle, time,
        fileio->m_pVoxelebXml->atmospherexml.enabled ? "_v_a" : "_v", kpos, false,
        voxelebBandNames(modelio->waves, modelio->isTemperature))) {
        throw std::runtime_error("VoxelEB GeoTIFF output failed");
    }
    if ((fileio->m_pVoxelebXml->microwavexml.enabled || fileio->m_pVoxelebXml->radarxml.enabled) && modelio->n_voxel > 0 &&
        modelio->m_voxelio && modelio->m_meshio && modelio->m_instanceio &&
        modelio->m_voxelio->m_pTempeBuffer && modelio->m_voxelio->m_pDirBuffer) {
        try {
            std::vector<histream::mw3d::VoxelTempState> voxelTemps;
            std::vector<float> voxelSmc;
            downloadVoxelState(modelio, voxelTemps, voxelSmc);
            const auto kinds = histream::mw3d::classifyVoxelMeshes(*modelio->m_meshio, fileio->m_pVoxelebXml->propxmls);
            histream::mw3d::VoxelSceneView view;
            view.grid = modelio->m_voxelio->nanoHandle.grid<int32_t>();
            view.voxels = &modelio->m_voxelio->voxellinks;
            view.meshes = &modelio->m_meshio->meshLinks;
            view.instances = &modelio->m_instanceio->instanceLinks;
            view.canopies = &modelio->m_meshio->canopies;
            view.soilsets = &modelio->m_meshio->soilsets;
            view.voxelTemps = &voxelTemps;
            if (!voxelSmc.empty()) view.voxelSoilMoisture = &voxelSmc;
            view.meshKindOverrides = &kinds;
            view.bsmSmc = modelio->m_meshio->bsm.SMC;
            view.voxelSizeXzy = modelio->voxelSize_XZY;
            view.voxelLengthM = modelio->stepsize_surface;
            histream::mw3d::VoxelViewRequest req;
            req.sensor = modelio->sensor;
            req.width = width;
            req.height = height;
            req.perspective = perspective;
            if (!perspective) { req.orthCx = cx; req.orthCy = cy; }
            req.angle = angle;
            req.time = time;
            req.kpos = kpos;
            req.outputDir = modelio->projectDir;
            if (fileio->m_pVoxelebXml->microwavexml.enabled &&
                !histream::mw3d::renderAndWriteVoxelMicrowave(view, fileio->m_pVoxelebXml->microwavexml, req, *fileio))
                std::cerr << "voxeleb: warning: passive microwave GeoTIFF output failed; continuing\n";
            if (fileio->m_pVoxelebXml->radarxml.enabled &&
                !histream::mw3d::renderAndWriteVoxelRadar(view, fileio->m_pVoxelebXml->radarxml, req, *fileio))
                std::cerr << "voxeleb: warning: active radar GeoTIFF output failed; continuing\n";
        } catch (const std::exception& error) {
            std::cerr << "voxeleb: warning: microwave/radar output failed (" << error.what() << "); continuing\n";
        }
    }
}
// 模块：把当前观测角度各波段的影像平均值追加到 result_statistics.txt。
// 步骤 1：回读 GPU 输出缓冲（布局同 output）；步骤 2：按 orthcorrect 多项式做正射重采样
//   （与 output 不同，此处不区分透视投影）；热红外且 isTemperature 时反演亮温。
// 步骤 3：每波段只对值 > 0 的像元求平均（0 视为无数据）；步骤 4：按波段追加一行
//   “t sza saa vza vaa wavelength mean”（表头在 run 中写入）。
void Voxeleb::outputTxt(std::shared_ptr<VoxelebIO>& modelio, std::shared_ptr<FileIO>& fileio, int kangle)
{
    const int width = modelio->imageSize.x;
    const int height = modelio->imageSize.y;
    const int nWave = modelio->n_wave;
    if (width <= 0 || height <= 0 || nWave <= 0
        || kangle < 0 || static_cast<size_t>(kangle) >= modelio->angles.size()) {
        return;
    }

    const size_t imageElements = static_cast<size_t>(width) * height;
    const size_t totalElements = imageElements * nWave;
    const VkDeviceSize bufferSize = totalElements * sizeof(float);
    std::vector<float> sourceData(totalElements);
    downloadDeviceBuffer(modelio, *(modelio->m_virtualio->m_pBufferStorage), sourceData.data(), bufferSize);

    Angle angle = modelio->angles[kangle];
    // A9-3：透视/UAV 投影与 output() 保持一致，不做正射多项式重采样，直接 1:1 统计避免扭曲裁切。
    const bool perspective = fileio->m_pVoxelebXml->sensorxml.projection == Projection::PERSPECTIVE;
    Eigen::VectorXd cx;
    Eigen::VectorXd cy;
    if (!perspective) m_pGeometry->orthcorrect(modelio, angle.vza, angle.vaa, cx, cy);

    std::vector<float> orthData(totalElements, 0.0f);
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            const size_t destination = static_cast<size_t>(j) * width + i;
            size_t source = destination;
            if (!perspective) {
                const int ii = static_cast<int>(i * cx[0] + j * cx[1] + i * j * cx[2] + cx[3]);
                const int jj = static_cast<int>(i * cy[0] + j * cy[1] + i * j * cy[2] + cy[3]);
                if (ii < 0 || ii >= width || jj < 0 || jj >= height) {
                    continue;
                }
                source = static_cast<size_t>(jj) * width + ii;
            }
            for (int band = 0; band < nWave; ++band) {
                const size_t bandOffset = static_cast<size_t>(band) * imageElements;
                float value = sourceData[bandOffset + source];
                if (modelio->isTemperature && !isOpticalWavelength(modelio->waves[band])
                    && value > 0.0f) {
                    value = inversePlanckTemperature(
                        modelio->waves[band], value);
                }
                if (value != 0.0f) {
                    orthData[bandOffset + destination] = value;
                }
            }
        }
    }

    // 步骤 3：逐波段统计正值像元均值，无有效像元时为 0。
    const float time = modelio->meteo.t;
    std::vector<float> meanValues(static_cast<size_t>(nWave), 0.0f);
    for (int band = 0; band < nWave; ++band) {
        const float* bandBegin = orthData.data() + static_cast<size_t>(band) * imageElements;
        double sum = 0.0;
        size_t count = 0;
        for (size_t pixel = 0; pixel < imageElements; ++pixel) {
            const float value = bandBegin[pixel];
            if (value > 0.0f) {
                sum += value;
                ++count;
            }
        }
        meanValues[static_cast<size_t>(band)] = count == 0
            ? 0.0f : static_cast<float>(sum / count);
    }

    // 步骤 4：以追加方式写统计行；路径用 Windows 反斜杠拼接。
    std::ofstream outfile(modelio->projectDir + "\\result_statistics.txt", std::ios::app);
    // A9-5：打不开/写失败改为抛异常，由 run() 观测循环的 try/catch 计入 productFailures
    //       （原先只 cerr 后 return，统计行缺失但退出码可为 0）。
    if (!outfile.is_open()) {
        throw std::runtime_error("could not open " + modelio->projectDir + "\\result_statistics.txt");
    }

    for (int band = 0; band < nWave; ++band) {
        outfile << time << " " << angle.sza << " " << angle.saa << " "
                << angle.vza << " " << angle.vaa << " " << modelio->waves[band] << " "
                << meanValues[static_cast<size_t>(band)]
                << "\n";
    }
    outfile.close();
    if (outfile.fail()) {  // A9-5：磁盘满等写入/刷新失败同样计为产品失败
        throw std::runtime_error("failed to write " + modelio->projectDir + "\\result_statistics.txt");
    }
}
// 模块：回读并校验本时间节点的体元状态，写出诊断文件（run 每节点调用，即使不导出过程数据）。
// 步骤 1：检查所需 GPU 缓冲存在，否则抛异常。
// 步骤 2：下载方向、净辐射、热通量、温度、光量子通量、气孔/表面阻抗缓冲到主机。
// 步骤 3：为每个有效体元调用 histream::energy_output::calculate 得到能量收支（Balance）。
// 步骤 4：必要时下载土壤剖面温度 TLAST。
// 步骤 5：写 diagnostics/physiology_node=*.json（及 .bin）：生理量统计与有效性检查，
//   发现非有限/无效状态则抛异常。
// 步骤 6：写 diagnostics/energy_balance_node=*.json：辐射/热通量收支、闭合残差、稳定度与
//   太阳可见性诊断。
// 输出的 .bin 为每体元 10 个 float32（小端）交错存放，偏移见 JSON 的 fields。
void Voxeleb::outputVoxel(std::shared_ptr<VoxelebIO> &modelio, std::shared_ptr<FileIO> &fileio, const VoxelHostOutput* host) {
    (void)fileio;
    if (!modelio || modelio->n_voxel <= 0) return;
    if (!modelio->m_voxelio || (!host && (
        !modelio->m_voxelio->m_pDirBuffer || !modelio->m_voxelio->m_pNetRadBuffer ||
        !modelio->m_voxelio->m_pFluxBuffer ||
        !modelio->m_voxelio->m_pTempeBuffer ||
        !modelio->m_voxelio->m_pPnetBuffer || !modelio->m_voxelio->m_pRssBuffer))) {
        throw std::runtime_error("Missing VoxelEB buffers required for state validation");
    }

    // 步骤 2：主机侧数组与下载函数（经暂存缓冲回读）。
    const size_t voxelCount = static_cast<size_t>(modelio->n_voxel);
    if (modelio->m_voxelio->voxellinks.size() < voxelCount) {
        throw std::runtime_error("VoxelEB link count does not match the GPU state");
    }
    VoxelHostOutput stagingOutput;
    const auto& records = host ? *host : stagingOutput;
    const auto& directions = records.directions;
    const auto& netRadiation = records.radiation;
    const auto& heatFlux = records.flux;
    const auto& temperatures = records.temperatures;
    const auto& photonFlux = records.photons;
    const auto& surfaceResistance = records.resistance;
    HostTiming timing("outputVoxel", modelio->k_node);
    // 为体元产品按需读回设备数组，复用统一暂存区下载逻辑。
    const auto download = [&](const nvvk::Buffer& source, void* destination, VkDeviceSize size) {
        downloadDeviceBuffer(modelio, source, destination, size);
    };
    if (!host) {
        stagingOutput.directions.resize(voxelCount);
        download(*modelio->m_voxelio->m_pDirBuffer, stagingOutput.directions.data(), voxelCount * sizeof(VoxelDir));
        stagingOutput.radiation.resize(voxelCount);
        download(*modelio->m_voxelio->m_pNetRadBuffer, stagingOutput.radiation.data(), voxelCount * sizeof(VoxelNetRad));
        stagingOutput.flux.resize(voxelCount);
        download(*modelio->m_voxelio->m_pFluxBuffer, stagingOutput.flux.data(), voxelCount * sizeof(VoxelHeatflux));
        stagingOutput.temperatures.resize(voxelCount);
        download(*modelio->m_voxelio->m_pTempeBuffer, stagingOutput.temperatures.data(), voxelCount * sizeof(VoxelTempe));
        stagingOutput.photons.resize(voxelCount);
        download(*modelio->m_voxelio->m_pPnetBuffer, stagingOutput.photons.data(), voxelCount * sizeof(VoxelPnet));
        stagingOutput.resistance.resize(voxelCount);
        download(*modelio->m_voxelio->m_pRssBuffer, stagingOutput.resistance.data(), voxelCount * sizeof(VoxelRss));
    } else if (directions.size() != voxelCount || netRadiation.size() != voxelCount || heatFlux.size() != voxelCount ||
               temperatures.size() != voxelCount || photonFlux.size() != voxelCount || surfaceResistance.size() != voxelCount) {
        throw std::runtime_error("VoxelEB native process buffers do not match the grid");
    }
    timing.lap("readback");

    // 体元 → 组分编码：土壤 1、植被 2、建筑 3、水体 5，其它为 0（0 表示不参与统计）；
    // 无效实例或网格引用也返回 0；本映射不产生编码 4。
    const auto componentForVoxel = [&](size_t voxel) -> float {
        if (!modelio->m_instanceio || !modelio->m_meshio || voxel >= modelio->m_voxelio->voxellinks.size()) return 0;
        const int instance = modelio->m_voxelio->voxellinks[voxel].instanceId;
        if (instance < 0 || instance >= static_cast<int>(modelio->m_instanceio->instanceLinks.size())) return 0;
        const int mesh = modelio->m_instanceio->instanceLinks[instance].meshId;
        if (mesh < 0 || mesh >= static_cast<int>(modelio->m_meshio->meshLinks.size())) return 0;
        const int type = modelio->m_meshio->meshLinks[mesh].type;
        return type == static_cast<int>(Type::SOIL) ? 1 : type == static_cast<int>(Type::VEGETATION) ? 2
            : type == static_cast<int>(Type::BUILDING) ? 3 : type == static_cast<int>(Type::WATER) ? 5 : 0;
    };

    // 是否带土壤剖面输出：船体钢板（建筑且 plateThickness > 0）或土壤方法 method == 2。
    const auto isProfileSoilVoxel = [&](size_t voxel) {
        if (!modelio->m_instanceio || !modelio->m_meshio ||
            voxel >= modelio->m_voxelio->voxellinks.size()) {
            return false;
        }
        const int instanceId = modelio->m_voxelio->voxellinks[voxel].instanceId;
        if (instanceId < 0 ||
            instanceId >= static_cast<int>(modelio->m_instanceio->instanceLinks.size())) {
            return false;
        }
        const int meshId = modelio->m_instanceio->instanceLinks[instanceId].meshId;
        if (meshId < 0 || meshId >= static_cast<int>(modelio->m_meshio->meshLinks.size())) {
            return false;
        }
        const MeshLink& meshLink = modelio->m_meshio->meshLinks[meshId];
        // Ship steel plate voxels also report their plate layers (outer to inner).
        if (meshLink.bioId >= 0 &&
            meshLink.bioId < static_cast<int>(modelio->m_meshio->soilsets.size()) &&
            meshLink.type == static_cast<int>(Type::BUILDING) &&
            modelio->m_meshio->soilsets[meshLink.bioId].plateThickness > 0.0f) {
            return true;
        }
        return meshLink.type == static_cast<int>(Type::SOIL) &&
            meshLink.bioId >= 0 &&
            meshLink.bioId < static_cast<int>(modelio->m_meshio->soilsets.size()) &&
            modelio->m_meshio->soilsets[meshLink.bioId].method == 2;
    };
    // 参与介质体元须为植被类型，冠层结构编码 2 对应火源、3 对应雾。
    const auto isParticipatingVoxel = [&](size_t voxel) {
        if (componentForVoxel(voxel) != 2) return false;
        const auto& link = modelio->m_voxelio->voxellinks[voxel];
        const auto& instance = modelio->m_instanceio->instanceLinks[link.instanceId];
        const int canopy = modelio->m_meshio->meshLinks[instance.meshId].canopyId;
        if (canopy < 0 || canopy >= static_cast<int>(modelio->m_meshio->canopies.size())) return false;
        const int structure = modelio->m_meshio->canopies[canopy].structureType;
        return structure == 2 || structure == 3;
    };
    // 步骤 3：逐体元能量收支。热红外反射/透射率取固定材质谱表（见下方注释）的末波段。
    //   Exchange 类型：参与介质 prescribedMedium，叶片 twoSidedLeaf，其它 singleSurface。
    std::vector<histream::energy_output::Balance> energyBalance(voxelCount);
    parallelVoxels(voxelCount, 4096, [&](size_t begin, size_t end) {
    for (size_t voxel = begin; voxel < end; ++voxel) {
        using namespace histream::energy_output;
        const float component = componentForVoxel(voxel);
        if (component == 0 || !modelio->m_voxelio->voxellinks[voxel].isValid) continue;
        const auto& link = modelio->m_voxelio->voxellinks[voxel];
        const auto& instance = modelio->m_instanceio->instanceLinks.at(link.instanceId);
        const auto& mesh = modelio->m_meshio->meshLinks.at(instance.meshId);
        // budget.comp reads the fixed 2002-band material table, not the
        // sensor-specific spectra. Its final band is the 10500 nm emissivity.
        // 2026-12-15：逐列土壤光谱时取该体元的变体行（与 budget.comp voxelSpectralId 一致）。
        const auto& spectralRows = modelio->voxelSpectralRows;
        const int spectralRow = voxel < spectralRows.size() && spectralRows[voxel] >= 0 ? spectralRows[voxel] : mesh.spectralId;
        const size_t thermalBand = static_cast<size_t>(spectralRow) * (N1 + 1) + N1;
        if (spectralRow < 0 || thermalBand >= modelio->m_meshio->fixedSpectrals.size()) {
            throw std::runtime_error("Missing VoxelEB thermal energy spectrum");
        }
        const auto& thermal = modelio->m_meshio->fixedSpectrals[thermalBand];
        const auto& radiation = netRadiation[voxel];
        const auto& flux = heatFlux[voxel];
        Input input;
        input.directShortwave = radiation.directVrad;
        input.diffuseShortwave = radiation.diffuseVrad;
        input.directLongwave = radiation.directTrad;
        input.diffuseLongwave = radiation.diffuseTrad;
        input.sunlitTemperature = temperatures[voxel].sunlit;
        input.shadedTemperature = temperatures[voxel].shaded;
        input.sunlitFraction = directions[voxel].solar;
        input.thermalReflectance = thermal.reflectance;
        input.thermalTransmittance = thermal.transmittance;
        input.sensibleSunlit = flux.Hsunlit;
        input.sensibleShaded = flux.Hshaded;
        input.latentSunlit = flux.LEsunlit;
        input.latentShaded = flux.LEshaded;
        input.storageSunlit = flux.Gsunlit;
        input.storageShaded = flux.Gshaded;
        input.exchange = isParticipatingVoxel(voxel) ? Exchange::prescribedMedium
            : component == 2 ? Exchange::twoSidedLeaf : Exchange::singleSurface;
        energyBalance[voxel] = calculate(input);
    }
    });
    timing.lap("energyBalance");
    // 步骤 4：仅在能量过程开启且 TLAST 缓冲存在时，才检查并下载土壤剖面温度。
    bool hasSoilProfile = false;
    if (modelio->isEnergyProcess && (host || modelio->m_voxelio->m_pTLASTBuffer)) {
        for (size_t voxel = 0; voxel < voxelCount && !hasSoilProfile; ++voxel) {
            hasSoilProfile = isProfileSoilVoxel(voxel);
        }
    }
    const auto& soilProfile = records.profile;
    if (hasSoilProfile && host && soilProfile.size() != voxelCount * TLAST_STRIDE)
        throw std::runtime_error("Missing native soil temperature profile");
    if (hasSoilProfile && !host) {
        // 2026-12-08 公式统一（规范 §1.17）：每体元 TLAST_STRIDE 个槽，方法 2 土柱 SOIL_COLUMN_LAYERS 层。
        stagingOutput.profile.resize(voxelCount * TLAST_STRIDE);
        download(*modelio->m_voxelio->m_pTLASTBuffer, stagingOutput.profile.data(),
                 voxelCount * TLAST_STRIDE * sizeof(TLAST));
    }
    timing.lap("soilProfileReadback");

    // 时间标签：meteo.t 为 年积日 + 日内小数；换算为 DOY<d>_<HH>-<MM>，进位处理四舍五入后的 1440 分钟。
    const double julianTime = static_cast<double>(modelio->meteo.t);
    int day = static_cast<int>(std::floor(julianTime));
    int totalMinutes = static_cast<int>(std::llround((julianTime - day) * 1440.0));
    if (totalMinutes >= 1440) {
        day += totalMinutes / 1440;
        totalMinutes %= 1440;
    }
    std::ostringstream time;
    time << "DOY" << day << '_' << std::setw(2) << std::setfill('0') << totalMinutes / 60
         << '-' << std::setw(2) << std::setfill('0') << totalMinutes % 60;

    // 步骤 5：生理诊断（10 项指标），单位见 metricUnits；光学量/通量下限检查见下方。
    // A separate diagnostic contract keeps existing process-record offsets stable.
    const std::filesystem::path diagnosticDirectory =
        std::filesystem::path(modelio->projectDir) / "diagnostics";
    std::filesystem::create_directories(diagnosticDirectory);
    const std::string diagnosticStem = "physiology_node=" + std::to_string(modelio->k_node) + "_T=" + time.str();
    static constexpr size_t metricCount = 10;
    const char* metricNames[metricCount] = {"directPar", "diffusePar", "rssSunlit", "rssShaded",
        "gppSunlit", "gppShaded", "netAssimilationSunlit", "netAssimilationShaded",
        "latentHeatSunlit", "latentHeatShaded"};
    const char* metricUnits[metricCount] = {"umol photons m-2 leaf s-1", "umol photons m-2 leaf s-1",
        "s m-1", "s m-1", "umol CO2 m-2 leaf s-1", "umol CO2 m-2 leaf s-1",
        "umol CO2 m-2 leaf s-1", "umol CO2 m-2 leaf s-1", "W m-2", "W m-2"};
    double sums[metricCount]{};
    float minima[metricCount], maxima[metricCount];
    size_t counts[metricCount]{}, invalidCounts[metricCount]{};
    std::fill_n(minima, metricCount, std::numeric_limits<float>::max());
    std::fill_n(maxima, metricCount, std::numeric_limits<float>::lowest());
    size_t invalidVoxelCount = 0, unhandledInvalidVoxelCount = 0, vegetationCount = 0;
    // 整理单个体元的阻力、碳通量和热量记录，不适用的字段填 NaN。
    const auto physiologyRecord = [&](size_t voxel, bool medium, float* values) {
        const auto& flux = heatFlux[voxel];
        const float record[metricCount] = {photonFlux[voxel].directPnet, photonFlux[voxel].diffusePnet,
            surfaceResistance[voxel].sunlit, surfaceResistance[voxel].shaded,
            flux.GPPsunlit, flux.GPPshaded, flux.NPPsunlit, flux.NPPshaded,
            flux.LEsunlit, flux.LEshaded};
        std::copy_n(record, metricCount, values);
        if (medium) {
            // Fire/fog have no leaf physiology and never initialize leaf rss.
            std::fill_n(values + 2, 6, std::numeric_limits<float>::quiet_NaN());
        }
    };
    if (modelio->isEnergyProcess) {
        std::ofstream diagnosticBinary(diagnosticDirectory / (diagnosticStem + ".bin"), std::ios::binary | std::ios::trunc);
        if (!diagnosticBinary) throw std::runtime_error("Cannot write physiology diagnostic binary");
        writeVoxelRecords(diagnosticBinary, voxelCount, metricCount, [&](size_t voxel, float* record) {
            physiologyRecord(voxel, isParticipatingVoxel(voxel), record);
        });
        diagnosticBinary.close();
        if (!diagnosticBinary) throw std::runtime_error("Cannot save physiology diagnostic binary");
    }
    timing.lap("physiologyFile");
    // 统计保持按体元顺序串行累加：double 求和与顺序有关，并行分块会改变末位。
    for (size_t voxel = 0; voxel < voxelCount; ++voxel) {
        const auto& flux = heatFlux[voxel];
        const bool medium = isParticipatingVoxel(voxel);
        float values[metricCount];
        physiologyRecord(voxel, medium, values);
        if (!modelio->m_voxelio->voxellinks[voxel].isValid || componentForVoxel(voxel) == 0) continue;
        // 体元有效性：温度、显热/储热通量、净辐射分量须为有限值，向阳比例须在 [0, 1]，
        //   适用闭合的体元其净辐射与能量残差也须有限。
        bool invalid = !std::isfinite(temperatures[voxel].sunlit) || !std::isfinite(temperatures[voxel].shaded)
            || !std::isfinite(flux.Hsunlit) || !std::isfinite(flux.Hshaded)
            || !std::isfinite(flux.Gsunlit) || !std::isfinite(flux.Gshaded)
            || !std::isfinite(directions[voxel].solar) || directions[voxel].solar < 0.0f || directions[voxel].solar > 1.0f
            || !std::isfinite(netRadiation[voxel].directVrad) || !std::isfinite(netRadiation[voxel].diffuseVrad)
            || !std::isfinite(netRadiation[voxel].directTrad) || !std::isfinite(netRadiation[voxel].diffuseTrad)
            || (energyBalance[voxel].closureApplicable &&
                (!std::isfinite(energyBalance[voxel].netRadiation) ||
                 !std::isfinite(energyBalance[voxel].energyResidual)));
        const bool vegetation = componentForVoxel(voxel) == 2 && !medium;
        if (vegetation) ++vegetationCount;
        for (size_t metric = 0; metric < metricCount; ++metric) {
            if (medium && metric >= 2 && metric < 8) continue;
            const bool valid = std::isfinite(values[metric]) &&
                (metric >= 6 || values[metric] >= 0.0f);
            invalid = invalid || !valid;
            if (!vegetation) continue;
            if (!valid) { ++invalidCounts[metric]; continue; }
            ++counts[metric];
            sums[metric] += values[metric];
            minima[metric] = std::min(minima[metric], values[metric]);
            maxima[metric] = std::max(maxima[metric], values[metric]);
        }
        if (invalid) {
            ++invalidVoxelCount;
            if (temperatures[voxel].retainedPreviousState == 0) ++unhandledInvalidVoxelCount;
        }
    }
    timing.lap("physiologyStats");
    const auto diagnosticPath = diagnosticDirectory / (diagnosticStem + ".json");
    std::ofstream diagnostic(diagnosticPath, std::ios::trunc);
    diagnostic << std::setprecision(9)
        << "{\n\"schemaVersion\":1,\"kind\":\"voxel-physiology-diagnostics\",\"node\":" << modelio->k_node
        << ",\"julianTime\":" << modelio->meteo.t << ",\"voxelCount\":" << voxelCount
        << ",\"vegetationCount\":" << vegetationCount << ",\"invalidVoxelCount\":" << invalidVoxelCount
        << ",\"retainedPreviousStateUnits\":" << modelio->energyRetainedPreviousStateCount
        << ",\"valid\":" << (invalidVoxelCount == 0 ? "true" : "false")
        << ",\"noData\":\"NaN\",\"aggregation\":\"unweighted leaf-canopy voxel states; participating media excluded; not canopy-area totals\"";
    if (modelio->isEnergyProcess) {
        diagnostic << ",\"dataFile\":\"" << diagnosticStem << ".bin\",\"dataType\":\"float32-little-endian\""
            << ",\"layout\":\"voxel-interleaved\",\"recordFloats\":" << metricCount;
    }
    diagnostic << ",\"fields\":[";
    for (size_t metric = 0; metric < metricCount; ++metric) {
        if (metric) diagnostic << ',';
        diagnostic << "{\"id\":\"" << metricNames[metric] << "\",\"unit\":\"" << metricUnits[metric]
            << "\",\"offset\":" << metric << ",\"finiteCount\":" << counts[metric]
            << ",\"invalidCount\":" << invalidCounts[metric] << ",\"min\":";
        if (counts[metric]) diagnostic << minima[metric]; else diagnostic << "null";
        diagnostic << ",\"max\":";
        if (counts[metric]) diagnostic << maxima[metric]; else diagnostic << "null";
        diagnostic << ",\"mean\":";
        if (counts[metric]) diagnostic << sums[metric] / counts[metric]; else diagnostic << "null";
        diagnostic << '}';
    }
    diagnostic << "]\n}\n";
    diagnostic.close();
    if (!diagnostic) throw std::runtime_error("Cannot save physiology diagnostics");
    // 主机端校验发现未被着色器回退的无效体元：2026-12-05 起只标注本节点“状态可疑”（收敛状态记为 warning、
    // 退出码 2），诊断 JSON 已写出，节点照常出图、运行继续（原先在出图之前抛异常，本节点与之后的节点都丢失）。
    if (unhandledInvalidVoxelCount != 0) {
        modelio->nodeStateSuspect = true;
        std::cerr << "voxeleb: warning: node " << modelio->k_node << " has " << unhandledInvalidVoxelCount
                  << " voxels with a non-finite or invalid state; node flagged, results kept; diagnostic: "
                  << diagnosticPath.string() << '\n';
    }
    if (host) {
        // Replace the prior attempt's per-node summary as well as its images.
        writeConvergenceDiagnostic(*modelio, diagnosticDirectory, fileio->m_pVoxelebXml->settingxml.maxUnconvergedFraction,
            host->nodeConvergence(*modelio), "native-cpu");
    }
    // 步骤 6：能量收支闭合诊断（6 项：吸收短波、吸收长波、发射长波、净辐射、热通量和、残差）。
    // Keep process binary offsets unchanged and expose closure separately.
    // Assess the refreshed final state even when process exports are disabled.
    {
        constexpr size_t balanceMetricCount = 6;
        const char* balanceNames[balanceMetricCount] = {
            "absorbedShortwave", "absorbedLongwave", "emittedLongwave",
            "netRadiation", "heatFluxSum", "energyResidual"};
        double balanceSums[balanceMetricCount]{};
        double balanceMin[balanceMetricCount], balanceMax[balanceMetricCount];
        std::fill_n(balanceMin, balanceMetricCount, std::numeric_limits<double>::max());
        std::fill_n(balanceMax, balanceMetricCount, std::numeric_limits<double>::lowest());
        size_t applicableCount = 0, prescribedMediumCount = 0;
        for (size_t voxel = 0; voxel < voxelCount; ++voxel) {
            if (!modelio->m_voxelio->voxellinks[voxel].isValid || componentForVoxel(voxel) == 0) continue;
            const auto& balance = energyBalance[voxel];
            if (!balance.closureApplicable) { ++prescribedMediumCount; continue; }
            if (temperatures[voxel].retainedPreviousState != 0) continue;
            ++applicableCount;
            const double values[balanceMetricCount] = {
                balance.absorbedShortwave, balance.absorbedLongwave, balance.emittedLongwave,
                balance.netRadiation, balance.heatFluxSum, balance.energyResidual};
            for (size_t metric = 0; metric < balanceMetricCount; ++metric) {
                balanceSums[metric] += values[metric];
                balanceMin[metric] = std::min(balanceMin[metric], values[metric]);
                balanceMax[metric] = std::max(balanceMax[metric], values[metric]);
            }
        }
        const auto path = diagnosticDirectory / ("energy_balance_node=" +
            std::to_string(modelio->k_node) + "_T=" + time.str() + ".json");
        std::ofstream balanceDiagnostic(path, std::ios::trunc);
        balanceDiagnostic << std::setprecision(12)
            << "{\n\"schemaVersion\":1,\"kind\":\"voxel-energy-balance-diagnostics\",\"node\":"
            << modelio->k_node << ",\"julianTime\":" << modelio->meteo.t
            << ",\"applicableVoxelCount\":" << applicableCount
            << ",\"prescribedMediumCount\":" << prescribedMediumCount
            << ",\"closureApplicable\":" << (applicableCount > 0 ? "true" : "false")
            << ",\"finalStateRefreshed\":" << (modelio->energyFinalized ? "true" : "false")
            << ",\"temperatureIterations\":" << modelio->energyIterations
            << ",\"budgetResidualToleranceWm2\":2"
            << ",\"budgetStatesOutsideTolerance\":" << modelio->energyFinalUnconvergedStateCount
            << ",\"retainedPreviousStateUnits\":" << modelio->energyRetainedPreviousStateCount
            << ",\"stabilityCorrection\":" << (modelio->stabilityCorrection ? "true" : "false")
            // 2026-12-08 公式统一（规范 §1.3）：场景 Deardorff w* 与场景平均显热（所有组分的有效风、Yang kB⁻¹）。
            << ",\"sceneConvectiveVelocity_m_s\":" << modelio->sceneConvectiveVelocity
            << ",\"sceneMeanSensibleHeat_W_m2\":" << modelio->sceneSensibleHeat;
        {
            // 2026-12-09 方法选项：本次运行实际使用的方法（canonical 名）。
            namespace ue = stream::unified;
            const auto& s = fileio->m_pVoxelebXml->settingxml;
            balanceDiagnostic << ",\"methodOptions\":{\"stabilityCorrection\":\""
                << (s.stabilityPrescribedL ? "prescribedL" : modelio->stabilityCorrection ? "true" : "false")
                << "\",\"heatRoughnessMethod\":\"" << ue::optionName(static_cast<ue::HeatRoughnessMethod>(s.heatRoughnessMethod))
                << "\",\"heatRoughnessKb\":" << s.heatRoughnessKb
                << ",\"urbanRoughnessMethod\":\"" << ue::optionName(static_cast<ue::UrbanRoughnessMethod>(modelio->urbanRoughnessMethod))
                << "\",\"longwaveFallback\":\"" << ue::optionName(static_cast<ue::LongwaveFallback>(s.longwaveFallback))
                << "\",\"skyAngularModel\":\"" << ue::optionName(static_cast<ue::SkyAngularModel>(modelio->skyAngularModel))
                << "\",\"canopyResistanceNetwork\":\"" << ue::optionName(static_cast<ue::CanopyResistanceNetwork>(modelio->canopyResistanceNetwork))
                << "\",\"soilBottomBoundary\":\"" << ue::optionName(static_cast<ue::SoilBottomBoundary>(modelio->soilBottomBoundary))
                << "\",\"photosynthesisModel\":\"" << ue::optionName(static_cast<ue::PhotosynthesisModel>(s.vegetationTemperatureMethod))
                << "\",\"diffuseSplit\":\"" << ue::optionName(static_cast<ue::DiffuseSplit>(modelio->diffuseFractionMode))
                << "\",\"windMethod\":\"" << (modelio->fluid.enabled ? (modelio->fluid.enhanced ? "fluid-enhanced" : "fluid-basic")
                    : modelio->urbanCanyon ? "canyon" : "uniform")
                << "\"}";
        }
        if (modelio->urbanCanyon)
            balanceDiagnostic << ",\"urbanCanyonAirTemperature_K\":" << modelio->fluidParameters.urbanExchange.w
                              << ",\"urbanPlanAreaIndex\":" << modelio->urbanIndices.plan
                              << ",\"urbanFrontalAreaIndex\":" << modelio->urbanIndices.frontal
                              << ",\"urbanPlanAreaIndexSource\":\"" << modelio->urbanIndices.planSource << "\""
                              << ",\"urbanFrontalAreaIndexSource\":\"" << modelio->urbanIndices.frontalSource << "\""
                              << ",\"urbanWallArea_m2\":" << modelio->urbanWallAreaM2
                              << ",\"urbanWallFallbackCount\":" << modelio->urbanWallFallbackCount
                              << ",\"urbanRoadCoefficient_W_m2_K\":" << modelio->fluidParameters.urbanExchange.y
                              << ",\"urbanCanyonSurfaceCoefficient_W_m2_K\":" << modelio->fluidParameters.urbanExchange.y
                              << ",\"urbanCanyonWind_m_s\":" << modelio->fluidParameters.urbanWinds.x
                              << ",\"urbanRoofWind_m_s\":" << modelio->fluidParameters.urbanWinds.y
                              << ",\"urbanCanyonConvectiveVelocity_m_s\":" << modelio->urbanConvectiveVelocity;
        if (modelio->stabilityCorrection) {
            balanceDiagnostic << ",\"stability\":{\"available\":" << (modelio->stabilityAvailable ? "true" : "false")
                << ",\"inverseObukhovLength\":" << modelio->inverseObukhov
                << ",\"zOverL\":" << modelio->inverseObukhov * modelio->stabilityHeight
                << ",\"effectiveHeight\":" << modelio->stabilityHeight
                << ",\"frictionVelocity\":" << modelio->frictionVelocity
                << ",\"sceneSensibleHeat\":" << modelio->stabilitySensibleHeat
                << ",\"aerodynamicUpdates\":" << modelio->stabilityAeroUpdates
                << ",\"lastZOverLChange\":" << modelio->stabilityChange
                << ",\"bracketFallbackIterations\":" << modelio->stabilityBracketIterations
                << ",\"convergence\":\"|d(z/L)| <= 0.02+0.02|z/L|, or |H - H(1/L)| <= 1 W m-2 with sign(1/L)*H <= 0.25 W m-2 or |z/L| <= 0.1; 1/L bracketing fallback after 50 iterations\""
                << ",\"basis\":\"scene 1/L from domain-mean H (per ground area) and ground-column mean u*; Paulson/linear MOST, -5<=z/L<=1\"}";
        }
        {
            // Direct-sun visibility rays (gap stage); details in scattering_node=*.json.
            const auto& solar = modelio->solarStats;
            float residualMax = 0.0f;
            std::memcpy(&residualMax, &solar.truncatedResidualMax, sizeof(residualMax));
            balanceDiagnostic << ",\"solarVisibility\":{\"tracedRays\":" << solar.tracedRays
                << ",\"solarTruncations\":" << solar.truncations
                << ",\"truncatedResidualSum\":" << solar.truncatedResidual
                << ",\"truncatedResidualMax\":" << residualMax
                << ",\"truncationErrorBoundMaxWm2\":" << residualMax * modelio->solarBeamIrradiance
                << ",\"thresholdStops\":" << solar.thresholdStops
                << ",\"thresholdErrorBoundWm2\":" << 1.0e-4 * modelio->solarBeamIrradiance << '}';
        }
        balanceDiagnostic
            << ",\"budgetResidualWithinTolerance\":"
            << (modelio->energyFinalized && modelio->energyFailedVoxelCount == 0 ? "true" : "false")
            << ",\"budgetStateCountBasis\":\"sunlit/shaded conditional states; water uses the shared mixed-state residual; not voxel count\""
            << ",\"aggregation\":\"unweighted applicable voxel flux densities; mixed leaf and surface area bases; not domain power or domain closure\""
            << ",\"energyResidualDefinition\":\"netRadiation-heatFluxSum; no clipping or forced closure\""
            << ",\"leafHeatFluxSum\":\"2*(H+LE); original H/LE fields remain per face; leaf G excluded\""
            << ",\"solidHeatFluxSum\":\"H+LE+G; G is soil/building conduction or water storage\""
            << ",\"prescribedMedium\":\"notApplicable; Rn process placeholder=0; excluded from statistics\""
            << ",\"stateTiming\":\"LW, exchange and physiology refreshed at exported surface temperatures before history advances; residual does not establish full physiological or air-state convergence\""
            << ",\"fields\":[";
        for (size_t metric = 0; metric < balanceMetricCount; ++metric) {
            if (metric) balanceDiagnostic << ',';
            balanceDiagnostic << "{\"id\":\"" << balanceNames[metric]
                << "\",\"unit\":\"W m-2\",\"count\":" << applicableCount << ",\"min\":";
            if (applicableCount) balanceDiagnostic << balanceMin[metric]; else balanceDiagnostic << "null";
            balanceDiagnostic << ",\"max\":";
            if (applicableCount) balanceDiagnostic << balanceMax[metric]; else balanceDiagnostic << "null";
            balanceDiagnostic << ",\"mean\":";
            if (applicableCount) balanceDiagnostic << balanceSums[metric] / applicableCount;
            else balanceDiagnostic << "null";
            balanceDiagnostic << '}';
        }
        balanceDiagnostic << "]\n}\n";
        balanceDiagnostic.close();
        if (!balanceDiagnostic) throw std::runtime_error("Cannot save energy balance diagnostics");
        std::cout << "ENERGY_BALANCE\tnode=" << modelio->k_node
            << "\titerations=" << modelio->energyIterations
            << "\tfinalStateRefreshed=" << modelio->energyFinalized
            << "\tstatesOutsideTolerance=" << modelio->energyFinalUnconvergedStateCount
            << "\tsolarTruncations=" << modelio->solarStats.truncations;
        if (modelio->stabilityCorrection) {
            std::cout << "\tstability=" << (modelio->stabilityAvailable ? "most" : "unavailable")
                << "\tinverseObukhov=" << modelio->inverseObukhov
                << "\tzOverL=" << modelio->inverseObukhov * modelio->stabilityHeight
                << "\tustar=" << modelio->frictionVelocity
                << "\tsceneH=" << modelio->stabilitySensibleHeat
                << "\taeroUpdates=" << modelio->stabilityAeroUpdates
                << "\tstabilityChange=" << modelio->stabilityChange;
        } else {
            std::cout << "\tstability=neutral";
        }
        std::cout << "\tdiagnostics=" << path.string() << std::endl;
    }
    timing.lap("balanceDiagnostic");

    // 步骤 7：过程数据导出（仅在 isRadiationProcess / isEnergyProcess 开启时），写入 process/ 目录：
    //   voxelthermal_T=*.bin（每体元 3 个 float：向阳温度 K、背阴温度 K、向阳比例）、
    //   首节点一次性的 voxel_scene_links.bin 与 material_sensor_spectra.csv、
    //   voxelrt_/voxeleb_T=*.bin/.json（逐体元过程量）、以及可选的 voxelfluid_T=*.bin/.json。
    if (!modelio->isRadiationProcess && !modelio->isEnergyProcess) return;

    const std::filesystem::path directory = std::filesystem::path(modelio->projectDir) / "process";
    std::filesystem::create_directories(directory);
    const float scale = std::max(0.0001f, modelio->stepsize_surface);
    // Preserve separate sunlit/shaded states for later mobile-camera rendering.
    const std::string thermalFile = "voxelthermal_T=" + time.str() + ".bin";
    std::vector<float> thermalState(voxelCount * 3);
    for (size_t voxel = 0; voxel < voxelCount; ++voxel) {
        thermalState[voxel * 3] = temperatures[voxel].sunlit;
        thermalState[voxel * 3 + 1] = temperatures[voxel].shaded;
        thermalState[voxel * 3 + 2] = std::clamp(directions[voxel].solar, 0.0f, 1.0f);
    }
    std::ofstream thermalBinary(directory / thermalFile, std::ios::binary | std::ios::trunc);
    thermalBinary.write(reinterpret_cast<const char*>(thermalState.data()),
                        static_cast<std::streamsize>(thermalState.size() * sizeof(float)));
    thermalBinary.close();
    if (!thermalBinary) throw std::runtime_error("Cannot save voxel thermal state");
    timing.lap("thermalState");

    // 仅在首个时间节点写一次静态文件：体元-场景链接（每体元 6 个 int32：
    //   instanceId、meshId、spectralId、canopyId、type、faceId）与材质光谱表。
    if (modelio->k_node == modelio->startTimeNode) {
        // Stable row order matches every hourly process and thermal-state file.
        std::vector<int32_t> links(voxelCount * 6);
        for (size_t voxel = 0; voxel < voxelCount; ++voxel) {
            const auto& link = modelio->m_voxelio->voxellinks.at(voxel);
            const auto& instance = modelio->m_instanceio->instanceLinks.at(link.instanceId);
            const auto& mesh = modelio->m_meshio->meshLinks.at(instance.meshId);
            const int32_t row[] = {link.instanceId, static_cast<int32_t>(instance.meshId),
                mesh.spectralId, mesh.canopyId, mesh.type, link.faceId};
            std::copy_n(row, 6, links.data() + voxel * 6);
        }
        std::ofstream linkBinary(directory / "voxel_scene_links.bin", std::ios::binary | std::ios::trunc);
        linkBinary.write(reinterpret_cast<const char*>(links.data()),
                         static_cast<std::streamsize>(links.size() * sizeof(int32_t)));
        linkBinary.close();
        if (!linkBinary) throw std::runtime_error("Cannot save voxel scene links");
        std::ofstream spectra(directory / "material_sensor_spectra.csv", std::ios::trunc);
        spectra << std::setprecision(9) << "spectral_id,wavelength_nm,reflectance,transmittance\n";
        const auto& optical = modelio->m_meshio->spectrals;
        const size_t bands = modelio->waves.size();
        for (size_t value = 0; bands > 0 && value < optical.size(); ++value) {
            spectra << value / bands << ',' << modelio->waves[value % bands] << ','
                    << optical[value].reflectance << ',' << optical[value].transmittance << '\n';
        }
        spectra.close();
        if (!spectra) throw std::runtime_error("Cannot save material spectra");
    }
    timing.lap("sceneLinks");
    // 写一类过程文件（type 为 "radiation" 或 "energy"）。每体元记录（float32 小端交错）：
    //   位置 3 个（体元中心 = (voxelId + 0.5)·stepsize_surface，m）+ 过程量 + [土壤剖面温度 TLASTNUM 个，
    //   仅 energy 且存在剖面] + 状态 2 个（组分编码、温度 K）。
    //   radiation 过程量 3 个：短波（散射 + 向阳比例·直射，VNIR 通道）、长波（TIR 通道）、净辐射；
    //   energy 过程量 5 个：LE、H、G、GPP、NPP。成对的向阳/背阴量按向阳比例加权求和。
    //   componentOffset 为状态字段起点的 float 偏移，recordFloats = componentOffset + 2。
    //   元数据 JSON 同时记录字段偏移与辐射/碳通量约定。
    const auto writeProcess = [&](const std::string& type) {
        // Radiation in VoxelEB is a time sequence of VoxelRT fields;
        // energy fluxes retain the VoxelEB model name.
        const std::string processModel =
            type == "radiation" ? "voxelrt" : "voxeleb";
        const std::string stem = processModel + "_T=" + time.str();
        const std::filesystem::path binaryPath = directory / (stem + ".bin");
        const std::filesystem::path metadataPath = directory / (stem + ".json");
        const bool writeSoilProfile = type == "energy" && hasSoilProfile;
        const int componentOffset = (type == "energy" ? 8 : 6) + (writeSoilProfile ? SOIL_COLUMN_LAYERS : 0);
        std::ofstream binary(binaryPath, std::ios::binary | std::ios::trunc);
        if (!binary) {
            throw std::runtime_error("Cannot write voxel process file: " + binaryPath.string());
        }
        const size_t recordFloats = static_cast<size_t>(componentOffset) + 2;
        writeVoxelRecords(binary, voxelCount, recordFloats, [&](size_t voxel, float* record) {
            const VoxelLink& link = modelio->m_voxelio->voxellinks[voxel];
            const float sunlit = std::clamp(directions[voxel].solar, 0.0f, 1.0f);
            const float shaded = 1.0f - sunlit;
            record[0] = (static_cast<float>(link.voxelId.x) + 0.5f) * scale;
            record[1] = (static_cast<float>(link.voxelId.y) + 0.5f) * scale;
            record[2] = (static_cast<float>(link.voxelId.z) + 0.5f) * scale;
            float* values = record + 3;
            if (type == "radiation") {
                values[0] = netRadiation[voxel].diffuseVrad +
                            sunlit * netRadiation[voxel].directVrad;
                values[1] = netRadiation[voxel].diffuseTrad +
                            sunlit * netRadiation[voxel].directTrad;
                values[2] = static_cast<float>(energyBalance[voxel].netRadiation);
            } else {
                values[0] = sunlit * heatFlux[voxel].LEsunlit + shaded * heatFlux[voxel].LEshaded;
                values[1] = sunlit * heatFlux[voxel].Hsunlit + shaded * heatFlux[voxel].Hshaded;
                values[2] = sunlit * heatFlux[voxel].Gsunlit + shaded * heatFlux[voxel].Gshaded;
                values[3] = sunlit * heatFlux[voxel].GPPsunlit + shaded * heatFlux[voxel].GPPshaded;
                values[4] = sunlit * heatFlux[voxel].NPPsunlit + shaded * heatFlux[voxel].NPPshaded;
            }
            if (writeSoilProfile) {
                float* layerTemperatures = record + 8;
                if (isProfileSoilVoxel(voxel)) {
                    for (int layer = 0; layer < SOIL_COLUMN_LAYERS; ++layer) {
                        const TLAST& temperature = soilProfile[voxel * TLAST_STRIDE + layer];
                        layerTemperatures[layer] =
                            sunlit * temperature.sunlit + shaded * temperature.shaded;
                    }
                } else {
                    std::fill_n(layerTemperatures, SOIL_COLUMN_LAYERS,
                                std::numeric_limits<float>::quiet_NaN());
                }
            }
            record[componentOffset] = componentForVoxel(voxel);
            record[componentOffset + 1] =
                sunlit * temperatures[voxel].sunlit + shaded * temperatures[voxel].shaded;
        });
        binary.close();

        std::ofstream metadata(metadataPath, std::ios::trunc);
        if (!metadata) {
            throw std::runtime_error("Cannot write voxel process metadata: " + metadataPath.string());
        }
        metadata << std::setprecision(9)
                 << "{\n  \"kind\": \"voxel-" << type << "-process\",\n"
                 << "  \"model\": \"" << processModel << "\",\n"
                 << "  \"processType\": \"" << type << "\",\n"
                 << "  \"geometry\": \"voxel\",\n"
                 << "  \"node\": " << modelio->k_node << ",\n"
                 << "  \"julianTime\": " << modelio->meteo.t << ",\n"
                 << "  \"time\": \"" << time.str() << "\",\n";
        if (!modelio->angles.empty()) {
            metadata << "  \"solarZenith\": " << modelio->angles.front().sza << ",\n"
                     << "  \"solarAzimuth\": " << modelio->angles.front().saa << ",\n";
        }
        metadata << "  \"voxelCount\": " << voxelCount << ",\n"
                 << "  \"voxelSize\": " << scale << ",\n"
                 << "  \"dataFile\": \"" << binaryPath.filename().string() << "\",\n"
                 << "  \"dataType\": \"float32-little-endian\",\n"
                 << "  \"layout\": \"voxel-interleaved\",\n"
                 << "  \"recordFloats\": "
                 << componentOffset + 2 << ",\n"
                 << "  \"componentOffset\": " << componentOffset << ",\n"
                 << "  \"energyState\": {\"finalStateRefreshed\":"
                 << (modelio->energyFinalized ? "true" : "false")
                 << ",\"temperatureIterations\":" << modelio->energyIterations
                 << ",\"budgetResidualToleranceWm2\":2,\"budgetStatesOutsideTolerance\":"
                 << modelio->energyFinalUnconvergedStateCount << "},\n"
                 << "  \"positionOffsets\": [0,1,2],\n"
                 << "  \"thermalState\": {\"dataFile\":\"" << thermalFile
                 << "\",\"recordFloats\":3,\"fields\":[\"sunlitTemperatureK\",\"shadedTemperatureK\",\"sunlitFraction\"]},\n"
                 << "  \"sceneLinks\": {\"dataFile\":\"voxel_scene_links.bin\",\"dataType\":\"int32-little-endian\",\"recordInts\":6,"
                    "\"fields\":[\"instanceId\",\"meshId\",\"spectralId\",\"canopyId\",\"type\",\"faceId\"]},\n"
                 << "  \"fields\": ";
        if (type == "radiation") {
            metadata << "[{\"id\":\"shortwaveRadiation\",\"label\":\"短波辐射 [W m⁻²]\",\"offset\":3},"
                        "{\"id\":\"longwaveRadiation\",\"label\":\"长波辐射 [W m⁻²]\",\"offset\":4},"
                        "{\"id\":\"netRadiation\",\"label\":\"净辐射 [W m⁻²]\",\"offset\":5},"
                        "{\"id\":\"temperature\",\"label\":\"温度 [K]\",\"offset\":" << componentOffset + 1 << "}],\n"
                     << "  \"radiationConvention\": {\n"
                     << "    \"shortwaveAndLongwaveFields\": \"absorbed diffuse (both leaf faces, full sphere) + sunlitFraction*absorbed direct\",\n"
                     << "    \"netRadiation\": \"independent absorbed shortwave + absorbed longwave - thermal emission\",\n"
                     << "    \"leafNetRadiation\": \"diffuse(SW+LW, both faces) + sunlitFraction*direct(SW+LW) - 2*emissivity*sigma*weighted(T^4); per leaf area\",\n"
                     << "    \"solidNetRadiation\": \"diffuse(SW+LW) + sunlitFraction*direct(SW+LW) - emissivity*sigma*weighted(T^4); per surface area\",\n"
                     << "    \"thermalSpectrum\": \"fixed 10500 nm material emissivity; sigma=5.670374419e-8 W m-2 K-4\",\n"
                     << "    \"prescribedMediumNetRadiation\": \"notApplicable; finite zero placeholder for fire/fog without a solved surface energy balance\",\n"
                     << "    \"stateTiming\": \"LW and heat flux refreshed at exported temperatures before history advances\"\n"
                     << "  },\n"
                     << "  \"energyBalanceDiagnostic\": \"../diagnostics/energy_balance_node=" << modelio->k_node
                     << "_T=" << time.str() << ".json\"\n}\n";
        } else {
            metadata << "[{\"id\":\"latentHeat\",\"label\":\"潜热 [W m⁻²]\",\"offset\":3},"
                        "{\"id\":\"sensibleHeat\",\"label\":\"显热 [W m⁻²]\",\"offset\":4},"
                        "{\"id\":\"surfaceHeatFlux\",\"label\":\"表面热通量 [W m⁻²]\",\"offset\":5},"
                        "{\"id\":\"gpp\",\"label\":\"GPP [μmol CO₂ m⁻²叶面积 s⁻¹]\",\"offset\":6},"
                        "{\"id\":\"npp\",\"label\":\"叶片净同化 [μmol CO₂ m⁻²叶面积 s⁻¹]\",\"offset\":7},"
                        "{\"id\":\"temperature\",\"label\":\"温度 [K]\",\"offset\":" << componentOffset + 1 << "}]";
            if (writeSoilProfile) {
                // 2026-12-08 公式统一（规范 §1.17）：共用土柱的单元中心深度（1 cm×1.3 到 3 m，17 层），下边界零通量。
                const std::vector<double> layers = stream::unified::soilColumnLayers();
                metadata << ",\n  \"soilProfile\": {\n"
                         << "    \"layerCount\": " << SOIL_COLUMN_LAYERS << ",\n"
                         << "    \"temperatureUnit\": \"degC\",\n"
                         << "    \"depthUnit\": \"m\",\n"
                         << "    \"depths\": [";
                double top = 0.0;
                for (int layer = 0; layer < SOIL_COLUMN_LAYERS; ++layer) {
                    const double thickness = layer < static_cast<int>(layers.size()) ? layers[static_cast<size_t>(layer)] : 0.0;
                    metadata << (layer ? "," : "") << top + 0.5 * thickness;
                    top += thickness;
                }
                metadata << "],\n    \"offsets\": [";
                for (int layer = 0; layer < SOIL_COLUMN_LAYERS; ++layer) metadata << (layer ? "," : "") << 8 + layer;
                metadata << "],\n"
                         << "    \"aggregation\": \"actual-soil-column\",\n"
                         << "    \"depthDefinition\": \"cell-centre\",\n"
                         << "    \"lowerBoundary\": \"zero-flux-at-3m\"\n"
                         << "  }";
            }
            metadata << ",\n  \"carbonConvention\": {\n"
                     << "    \"spatialBasis\": \"leaf-area\",\n"
                     << "    \"unit\": \"umol CO2 m-2 leaf s-1\",\n"
                     << "    \"gpp\": \"gross leaf photosynthesis Ag\",\n"
                     << "    \"npp\": \"net leaf assimilation Ag-Rd; excludes stem and root respiration\"\n"
                     << "  }";
            metadata << "\n}\n";
        }
        std::cout << "PROCESS\t" << metadataPath.string() << std::endl;
    };
    if (modelio->isRadiationProcess) writeProcess("radiation");
    timing.lap("radiationProcess");
    if (modelio->isEnergyProcess) writeProcess("energy");
    timing.lap("energyProcess");
    // 流体过程导出（能量过程且启用流体时）：下载速度场 A 与标量场 A，按网格顺序写出。
    //   每格记录 8 个 float（启用 airEnabled 时 10 个）：位置 xyz（m）、速度 xyz、
    //   标量 x（空气温度 K）、标量 y（烟雾浓度）、[水汽压 hPa、相对湿度 %]。
    //   索引顺序：y 为最外层（index / (nx·nz)），其次 z，最内层 x。
    if (modelio->isEnergyProcess && modelio->fluid.enabled &&
        modelio->m_pFluidVelocityA && modelio->m_pFluidScalarA &&
        modelio->fluidCellCount > 0) {
        const size_t cellCount = static_cast<size_t>(modelio->fluidCellCount);
        std::vector<glm::vec4> velocity(cellCount);
        std::vector<glm::vec4> scalar(cellCount);
        download(*modelio->m_pFluidVelocityA, velocity.data(), cellCount * sizeof(glm::vec4));
        download(*modelio->m_pFluidScalarA, scalar.data(), cellCount * sizeof(glm::vec4));

        const std::string stem = "voxelfluid_T=" + time.str();
        const std::filesystem::path binaryPath = directory / (stem + ".bin");
        const std::filesystem::path metadataPath = directory / (stem + ".json");
        std::ofstream binary(binaryPath, std::ios::binary | std::ios::trunc);
        if (!binary) throw std::runtime_error("Cannot write fluid process file: " + binaryPath.string());
        const int nx = modelio->fluidGridSize.x;
        const int nz = modelio->fluidGridSize.z;
        const int layer = nx * nz;
        const bool outputHumidity = modelio->terrainEnvironment.airEnabled;
        const size_t recordFloats = outputHumidity ? 10U : 8U;
        writeVoxelRecords(binary, cellCount, recordFloats, [&](size_t index, float* output) {
            const int y = static_cast<int>(index) / layer;
            const int remainder = static_cast<int>(index) - y * layer;
            const int z = remainder / nx;
            const int x = remainder - z * nx;
            const float vapor = outputHumidity ? std::clamp(scalar[index].z, 0.0f,
                TerrainEnvironment::saturationHpa(scalar[index].x - 273.15f)) : 0.0f;
            const float relativeHumidity = outputHumidity ? 100.0f * vapor /
                std::max(0.001f, TerrainEnvironment::saturationHpa(scalar[index].x - 273.15f)) : 0.0f;
            const float record[10] = {
                (x + 0.5f) * modelio->fluidParameters.spacingTime.x,
                (y + 0.5f) * modelio->fluidParameters.spacingTime.y,
                (z + 0.5f) * modelio->fluidParameters.spacingTime.z,
                velocity[index].x, velocity[index].y, velocity[index].z,
                scalar[index].x, scalar[index].y, vapor, relativeHumidity
            };
            std::copy_n(record, recordFloats, output);
        });
        binary.close();

        std::ofstream metadata(metadataPath, std::ios::trunc);
        if (!metadata) throw std::runtime_error("Cannot write fluid process metadata: " + metadataPath.string());
        metadata << std::setprecision(9)
                 << "{\n  \"kind\": \"voxel-fluid-process\",\n"
                 << "  \"model\": \"voxelfluid\",\n"
                 << "  \"processType\": \"fluid\",\n"
                 << "  \"geometry\": \"voxel\",\n"
                 << "  \"node\": " << modelio->k_node << ",\n"
                 << "  \"julianTime\": " << modelio->meteo.t << ",\n"
                 << "  \"time\": \"" << time.str() << "\",\n"
                 << "  \"voxelCount\": " << cellCount << ",\n"
                 << "  \"voxelSize\": " << modelio->fluidParameters.spacingTime.x << ",\n"
                 << "  \"gridSize\": [" << modelio->fluidGridSize.x << ','
                 << modelio->fluidGridSize.y << ',' << modelio->fluidGridSize.z << "],\n"
                 << "  \"relaxationTime\": {\"requested\": " << modelio->fluidRelaxationRequested
                 << ", \"used\": " << modelio->fluidRelaxationUsed << ", \"clamped\": "
                 << (modelio->fluidRelaxationUsed != modelio->fluidRelaxationRequested ? "true" : "false")
                 << ", \"stableRange\": [0.52, 1.95]},\n"
                 << "  \"dataFile\": \"" << binaryPath.filename().string() << "\",\n"
                 << "  \"dataType\": \"float32-little-endian\",\n"
                 << "  \"layout\": \"voxel-interleaved\",\n"
                 << "  \"recordFloats\": " << recordFloats << ",\n"
                 << "  \"positionOffsets\": [0,1,2],\n"
                 << "  \"fields\": [{\"id\":\"windX\",\"label\":\"X 风速 [m s⁻¹]\",\"offset\":3},"
                    "{\"id\":\"windVertical\",\"label\":\"垂直风速 [m s⁻¹]\",\"offset\":4},"
                    "{\"id\":\"windY\",\"label\":\"Y 风速 [m s⁻¹]\",\"offset\":5},"
                    "{\"id\":\"airTemperature\",\"label\":\"空气温度 [K]\",\"offset\":6},"
                    "{\"id\":\"smoke\",\"label\":\"烟雾浓度 [0–1]\",\"offset\":7}"
                 << (outputHumidity ? ",{\"id\":\"vaporPressure\",\"label\":\"水汽压 [hPa]\",\"offset\":8},"
                    "{\"id\":\"relativeHumidity\",\"label\":\"相对湿度 [%]\",\"offset\":9}" : "")
                 << "]\n}\n";
        std::cout << "PROCESS\t" << metadataPath.string() << std::endl;
    }
}

// 模块：把流体（LBM）场在指定高度的水平切片写成 GeoTIFF（每个时间节点调用一次）。
// 步骤 1：未启用流体/未请求输出/缓冲缺失/网格尺寸非法时直接返回。
// 步骤 2：下载元数据（及按需的速度场、标量场）。
// 步骤 3：按 fluid.outputHeight 求切片层 layerY（限幅到 [0, ny-1]），抽取该层的风与气温。
// 步骤 4：写 fluid_wind_H=*m_T=*.tif（4 波段）与 fluid_air_temperature_H=*m_T=*.tif（1 波段）。
// 约定：网格索引 x + nx·(z + nz·y)，y 为竖直层；无数据值为 NaN；气温由 K 转为 °C。
void Voxeleb::outputFluidSlices(std::shared_ptr<VoxelebIO>& modelio)
{
    if (!modelio || !modelio->fluid.enabled
        || (!modelio->fluid.outputWind && !modelio->fluid.outputAirTemperature)
        || modelio->fluidCellCount == 0 || !modelio->m_pFluidMeta
        || (modelio->fluid.outputWind && !modelio->m_pFluidVelocityA)
        || (modelio->fluid.outputAirTemperature && !modelio->m_pFluidScalarA)) {
        return;
    }

    const int nx = modelio->fluidGridSize.x;
    const int ny = modelio->fluidGridSize.y;
    const int nz = modelio->fluidGridSize.z;
    if (nx <= 0 || ny <= 0 || nz <= 0) return;

    const size_t cellCount = static_cast<size_t>(modelio->fluidCellCount);
    std::vector<FluidCellMeta> meta(cellCount);
    std::vector<glm::vec4> velocity;
    std::vector<glm::vec4> scalar;
    if (modelio->fluid.outputWind) velocity.resize(cellCount);
    if (modelio->fluid.outputAirTemperature) scalar.resize(cellCount);

    // 读取流体格点相关缓冲，供水平切片按线性下标取样。
    const auto download = [&](const nvvk::Buffer& source, void* destination, VkDeviceSize size) {
        downloadDeviceBuffer(modelio, source, destination, size);
    };
    download(*modelio->m_pFluidMeta, meta.data(), cellCount * sizeof(FluidCellMeta));
    if (modelio->fluid.outputWind) {
        download(*modelio->m_pFluidVelocityA, velocity.data(), cellCount * sizeof(glm::vec4));
    }
    if (modelio->fluid.outputAirTemperature) {
        download(*modelio->m_pFluidScalarA, scalar.data(), cellCount * sizeof(glm::vec4));
    }

    const double julianTime = modelio->meteo.t;
    const int day = static_cast<int>(std::floor(julianTime));
    const int minutes = static_cast<int>(std::llround((julianTime - day) * 1440.0));
    const histream::ObservationMinute time{day + minutes / 1440, minutes % 1440};
    histream::voxeleb::writeFluidRasters(modelio->projectDir, {nx, ny, nz},
        {std::max(0.0001f, modelio->fluidParameters.spacingTime.x),
         std::max(0.0001f, modelio->fluidParameters.spacingTime.y),
         std::max(0.0001f, modelio->fluidParameters.spacingTime.z)},
        modelio->sceneOrigin_XYZ.x, modelio->sceneOrigin_XYZ.y + modelio->sceneSize_XYZ.y,
        modelio->fluid.outputHeight, time, modelio->fluid.outputWind, modelio->fluid.outputAirTemperature,
        [&](std::size_t index) {
            const glm::vec3 wind = modelio->fluid.outputWind ? glm::vec3(velocity[index]) : glm::vec3(0.0f);
            return histream::voxeleb::FluidRasterCell{meta[index].kind == 1, {wind.x, wind.y, wind.z},
                modelio->fluid.outputAirTemperature ? scalar[index].x : 0.0f};
        });
}


// 模块：气溶胶条件载入。目前只有 AeroType::ONE（单一条件）被写入 aeroconds；
//   image 与 gridCal 分支为未实现的占位（只有无用的局部变量）；函数固定返回 false。
bool Voxeleb::uploadAero(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &modelio) {


    if(fileio->m_pVoxelebXml->aerocondxml.aerotype == AeroType::ONE) {
        modelio->aeroconds.emplace_back(fileio->m_pVoxelebXml->aerocondxml.aerocond);
        // 2026-12-09 方法选项（决定 #1）：关 MOST 时只有 stabilityCorrection = "prescribedL" 才用 XML 给定的 L
        // （aeresist.comp 非 MOST 变体 sceneInverseObukhov）；false 为纯中性，L 置 0。工程 JSON 的 L 本来就是 0。
        if (!fileio->m_pVoxelebXml->settingxml.stabilityPrescribedL) {
            modelio->aeroconds.back().L = 0.0f;
        } else if (modelio->aeroconds.back().L != 0.0f) {
            std::cout << "STABILITY_CORRECTION\tprescribedL\tL=" << modelio->aeroconds.back().L << std::endl;
        }
    }else if (fileio->m_pVoxelebXml->aerocondxml.aerotype == AeroType::image)
    {
        int a = 10;
    }else if(fileio->m_pVoxelebXml->aerocondxml.aerotype == AeroType::gridCal){
        int b = 10;
    }

    return false;


}
// runObserver（STREAM_ENGINE_OBSERVER_MANIFEST 观测器模式）的实现在 observer_capture.inl 中，
//   通过 #include 并入本编译单元（该文件不在本次整理范围）。
#include "observer_capture.inl"
