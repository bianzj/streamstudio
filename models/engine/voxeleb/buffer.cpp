// ==========================================================================
// 文件：buffer.cpp
// 功能：VoxelEB（体元能量平衡）模式的 GPU 缓冲创建与销毁：把 VoxelebIO 里的 CPU 数据
//       （材质/热/冠层表、网格、体元链接、气象、状态初值、流体网格等）上传为 Vulkan 缓冲。
// 主要模块：
//   1. Buffer::createBuffer  按“表上传 → 温度初值 → 稠密流体网格 → 场景几何 → 加速结构 →
//                            观测/光源 → 辐射场 → 气动/气象 → 生物/空气 → 蒸散/土壤状态 →
//                            输出影像”的顺序创建全部缓冲（步骤编号见函数内注释）
//   2. Buffer::destroy       按创建的对应关系销毁缓冲
// 数据流：VoxelebIO（及 meshio、instanceio、voxelio、surfio、virtualio）→ 本文件 →
//         各 IO 对象上的 nvvk::Buffer 句柄 + 推送常量中的设备地址 → voxeleb 的各计算着色器。
// 关系：声明见 buffer.h；由 voxeleb.cpp 调用（createBuffer 在初始化，destroy 在收尾）；
//       布局定义见 shared/histream/structs_cg.h（须与 GLSL 对齐），输出尺寸检查见 shared/histream/outputsize.h。
// 约定：温度缓冲内单位为 K（气温 Ta 为 °C，加 273.15 换算）；TLAST 土壤温度剖面单位为 °C；
//       空气采样高度 [m]、风速 [m s-1]、水汽压 [hPa]、CO2 [ppm]；
//       流体网格索引轴为 (x, y=垂直, z)，线性索引 x + nx·(z + nz·y)。
// ==========================================================================

//
// Created by admin on 2024/1/28.
//

#include "../shared/histream/buffercheck.h"
#include "../shared/io/engine_environment.h"
#include "buffer.h"
#include "../shared/histream/outputsize.h"
#include "../shared/geometry/voxellimits.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/proxymesh.h"
#include "../shared/physics/unified_exchange.h"  // 2026-12-08 公式统一：soilColumnLayers（§1.17）
#include "voxel_ground_height.h"  // 2026-12-15：土壤顶面高度（与逐体元水柱列高程同一函数）

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <iostream>

namespace {
// 作用：流体网格的竖直范围（m）。增强流体风要把参考高度的平均风保持为气象风速，所以还要盖过参考高度并留出上方空间。
double fluidVerticalExtentM(const VoxelebIO& io, double step)
{
    double extent = std::max<double>(io.sceneSize_XYZ.z, io.fluid.outputHeight + 0.5 * step);
    if (io.fluid.enabled && io.fluid.enhanced && !io.meteos.empty()) {
        const double reference = std::max(2.0, static_cast<double>(io.meteos.front().z));
        extent = std::max({extent, 1.5 * reference, reference + 2.0 * step});
    }
    return extent;
}

// 作用：稠密流体网格的实际水平间距（2026-12-05 规模护栏，健壮优先）。
// 按配置的 fluid.voxelSize 估算单元数，超过任一上限时自动加粗间距（各向同性放大）直到放得下，并在 stderr
// 告警一次：32 位分布函数下标（19×单元 ≤ 2³²−1）、单个缓冲不超过 maxStorageBufferRange 与
// maxMemoryAllocationSize（LBM 分布每单元 76 B）、全部流体缓冲（约 300 B/单元）不超过显存的 40 %。
// 原先只查 32 位下标且超限直接中止；显存不够时在分配处崩溃或得到空句柄。
float effectiveFluidSpacing(const std::shared_ptr<VoxelebIO>& io)
{
    const float requested = std::max(0.1f, io->fluid.voxelSize);
    if (!io->fluid.enabled) return requested;
    constexpr double kLbmBytesPerCell = 19.0 * 4.0;
    constexpr double kAllBytesPerCell = 300.0;
    double budget = static_cast<double>(std::numeric_limits<uint32_t>::max() / 19U);
    if (io->m_physicalDevice) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(io->m_physicalDevice, &properties);
        budget = std::min(budget, static_cast<double>(properties.limits.maxStorageBufferRange) / kLbmBytesPerCell);
        budget = std::min(budget, static_cast<double>(voxellimits::maxMemoryAllocationSize(io->m_physicalDevice)) / kLbmBytesPerCell);
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(io->m_physicalDevice, &memory);
        VkDeviceSize deviceLocal = 0;
        for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap)
            if (memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                deviceLocal = std::max(deviceLocal, memory.memoryHeaps[heap].size);
        if (deviceLocal > 0) budget = std::min(budget, 0.4 * static_cast<double>(deviceLocal) / kAllBytesPerCell);
    }
    // 用候选间距估算三个方向向上取整后的总格点数，竖向需覆盖参考高度。
    const auto cells = [&](float spacing) -> double {
        const double step = spacing;
        const double vertical = fluidVerticalExtentM(*io, step);
        return std::max<double>(1.0, std::ceil(io->sceneSize_XYZ.x / step)) * std::max<double>(1.0, std::ceil(vertical / step))
            * std::max<double>(1.0, std::ceil(io->sceneSize_XYZ.y / step));
    };
    float spacing = requested;
    for (int attempt = 0; attempt < 64 && cells(spacing) > budget; ++attempt)
        spacing *= static_cast<float>(std::max(1.05, std::cbrt(cells(spacing) / budget)));
    if (spacing != requested) {
        static bool warned = false;
        if (!warned)
            std::cerr << "voxeleb: warning: fluid grid at " << requested << " m would need " << static_cast<uint64_t>(cells(requested))
                      << " cells (limit " << static_cast<uint64_t>(budget) << " for this GPU); using " << spacing
                      << " m instead (coarser wind field, results kept)\n";
        warned = true;
    }
    return spacing;
}
// Classify static building links once, after clipping and ownership resolution.
// 1..5 are explicit grid faces; 0 is a single-state surface with an OBJ normal.
void initializeUrbanSurfaces(VoxelebIO& io, std::vector<VoxelRaa>& raa) {
    const auto& voxels = *io.m_voxelio;
    const auto& instances = io.m_instanceio->instanceLinks;
    const auto& meshes = *io.m_meshio;
    const auto grid = io.voxelSize_XZY;
    const size_t columns = size_t(grid.x) * size_t(grid.z);
    std::unordered_map<size_t, float> roofAbove;
    std::unordered_map<size_t, float> roofTop;
    const double dx = io.stepsize_surface;
    const double gridWall = dx > 0.0 && io.stepsize_height > 0.0 ? io.stepsize_height / dx : 1.0;
    double projected = 0.0, wallArea = 0.0;
    io.urbanWallFallbackCount = 0;
    for (size_t i = 0; i < raa.size(); ++i) {
        const auto& v = voxels.voxellinks[i];
        if (!v.isValid || size_t(v.instanceId) >= instances.size()) continue;
        const auto meshId = instances[v.instanceId].meshId;
        if (size_t(meshId) >= meshes.meshLinks.size()) continue;
        const auto& mesh = meshes.meshLinks[meshId];
        if (mesh.type != static_cast<int>(Type::BUILDING) || size_t(mesh.bioId) >= meshes.soilsets.size()
            || meshes.soilsets[mesh.bioId].thermalClass != 0) continue;
        const bool roof = v.faceId == 5 || (v.faceId == 0 &&
            (std::abs(v.normal.y) >= 0.7071f || glm::length(v.normal) < 0.5f));
        raa[i].urbanSurface = roof ? 3 : 2;
        const float clipped = i < voxels.buildingFaceAreas.size() ? voxels.buildingFaceAreas[i] : 0.0f;
        const bool measured = clipped > 0.0f && std::isfinite(clipped);
        if (roof) {
            // Use projected fractions, not a whole column for each roof edge.
            // Cap at one horizontal cell even for stacked roofs.
            if ((v.faceId == 5 || measured) && v.voxelId.x >= 0 && v.voxelId.x < grid.x
                && v.voxelId.z >= 0 && v.voxelId.z < grid.z) {
                auto& cover = roofAbove[size_t(v.voxelId.z) * grid.x + v.voxelId.x];
                cover = std::min(1.0f, cover + (v.faceId == 5 ? 1.0f : clipped * std::abs(v.normal.y)));
                // 体元顶面朝上（faceId 5）的屋顶在格子顶边；网格面元的屋顶在格子内部，取格子中心，避免平均高度偏高半格。
                float& top = roofTop[size_t(v.voxelId.z) * grid.x + v.voxelId.x];
                top = std::max(top, float(v.voxelId.y) + (v.faceId == 5 ? 1.0f : 0.5f));
            }
            continue;
        }
        if (v.faceId == 0 && !measured) ++io.urbanWallFallbackCount;
        raa[i].urbanArea = measured ? clipped : float(gridWall);
        wallArea += raa[i].urbanArea;
        if (v.faceId != 0) projected += urban::frontalProjection(gridWall, 1.0, 0.0);
        else if (measured) projected += urban::frontalProjection(clipped, v.normal.x, v.normal.z);
    }
    io.urbanWallAreaM2 = wallArea * dx * dx;
    double roofColumns = 0.0;
    for (const auto& column : roofAbove) roofColumns += column.second;
    if (io.urbanCanyon.automatic) {
        double topSum = 0.0;
        for (const auto& column : roofTop) topSum += column.second;
        const double meanHeight = roofTop.empty() ? 0.0 : topSum / double(roofTop.size()) * io.stepsize_height;
        const char* reason = nullptr;
        io.urbanCanyon = urban::automaticCanyon(io.urbanCanyon, meanHeight, roofColumns / double(columns),
            wallArea / double(columns), io.meteos.empty() ? 0.0 : double(io.meteos.front().z), reason);
        if (reason) {
            std::cout << "URBAN_CANYON\tauto\tuniform wind\treason=" << reason << std::endl;
            for (auto& item : raa) item = VoxelRaa{0};
        } else {
            std::cout << "URBAN_CANYON\tauto\tbuildingHeight=" << io.urbanCanyon.buildingHeight
                      << "\tstreetWidth=" << io.urbanCanyon.streetWidth << std::endl;
        }
    }
    io.urbanIndices = urban::resolveAreaIndices(io.urbanCanyon, roofColumns, double(columns), projected, double(columns));
}
}  // namespace

// 模块：createBuffer——VoxelEB 模式一次性创建全部 GPU 缓冲（参数 voxellstio 即 VoxelebIO）。
// 输入：VoxelebIO 里的材质/热/冠层表、体元链接、气象节点、流体与地形环境设置、传感器/光源等；
// 输出：写回各 IO 对象中的 m_p*Buffer（nvvk::Buffer 的 shared_ptr），并填写推送常量里的
//       设备地址（radianceAddress、scatteringStatsAddress）与 imageEnvironment 开关。
// 步骤：1 材质/热/冠层表；2 体元温度初值；3 稠密流体网格（风/温湿初值、稀疏→稠密映射、D3Q19、参数）；
//       4 场景网格、实例/体元链接、NanoVDB；5 加速结构；6 传感器/光源/波长/大气/方向；
//       7 辐射场与诊断缓冲、净辐射、Pnet；8 气动参数；9 气象与 Raa；10 生物参数与空气；
// 副作用：每个缓冲经临时命令缓冲上传并同步等待（submitAndWait），因此只应在初始化时调用。
bool Buffer::createBuffer(std::shared_ptr<VoxelebIO> &voxellstio){

    VkDevice & m_device = voxellstio->m_device;
    nvvk::Queue &m_queue  = voxellstio->m_queues[eGCT];
    auto & meshio = voxellstio->m_meshio;
    auto & instanceio = voxellstio->m_instanceio;
    auto & virtualio = voxellstio->m_virtualio;
    auto & m_pAlloc = voxellstio->m_pAlloc;
    auto & voxelio = voxellstio->m_voxelio;
    auto & surfio = voxellstio->m_surfio;
    auto n_voxel = voxellstio->n_voxel;
    auto & m_pAccelStruct = voxellstio->m_pAccelStruct;
    auto & defined = voxellstio->m_defined;
    // 流体网格实际间距（超出显存/缓冲上限时已自动加粗，见 effectiveFluidSpacing）。
    const float fluidSpacing = effectiveFluidSpacing(voxellstio);

    // 步骤 1：光谱、固定光谱、热参数与冠层表，非空时才上传为存储缓冲。
    nvvk::CommandPool cmdGen(m_device, m_queue.familyIndex);

    // Scene-size limits: every per-voxel table below is a descriptor-bound storage buffer (<= maxStorageBufferRange)
    // and the 1D dispatches need ceil(N/64) work groups. Explicit errors with the voxel count and the limit; before
    // this check an oversize scene was truncated or read out of bounds without any message. The radiance buffer
    // (voxelRads) is addressed by device address with 64-bit element indices (shader/voxel_radindex.glsl), so only
    // the VRAM of the machine limits it.
    if (n_voxel > 0) {
        const uint64_t voxels = static_cast<uint64_t>(n_voxel);
        const VkPhysicalDevice device = voxellstio->m_physicalDevice;
        voxellimits::requireStorageRange(device, "VoxelEB", "voxel link", voxels, sizeof(VoxelLink));
        voxellimits::requireStorageRange(device, "VoxelEB", "voxel direction", voxels, sizeof(VoxelDir));
        voxellimits::requireStorageRange(device, "VoxelEB", "voxel temperature", voxels, sizeof(VoxelTempe));
        voxellimits::requireStorageRange(device, "VoxelEB", "voxel net radiation", voxels, sizeof(VoxelNetRad));
        voxellimits::requireStorageRange(device, "VoxelEB", "voxel PAR", voxels, sizeof(VoxelPnet));
        voxellimits::requireStorageRange(device, "VoxelEB", "aerodynamic resistance", voxels, sizeof(VoxelRaa));
        voxellimits::requireStorageRange(device, "VoxelEB", "surface resistance", voxels, sizeof(VoxelRss));
        voxellimits::requireStorageRange(device, "VoxelEB", "leaf air state", voxels, sizeof(VoxelAir));
        voxellimits::requireStorageRange(device, "VoxelEB", "heat flux", voxels, sizeof(VoxelHeatflux));
        voxellimits::requireStorageRange(device, "VoxelEB", "temperature history (TLAST)", voxels,
                                         static_cast<uint64_t>(TLAST_STRIDE) * sizeof(TLAST));
        voxellimits::requireDispatch(device, "VoxelEB", voxels, GROUP_SIZEX);
    }

    // spectral
    if (meshio->spectrals.size() > 0)
    {
        VkCommandBuffer cmdBufSpectral = cmdGen.createCommandBuffer();
        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        meshio->m_pBufferSpectral = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufSpectral, meshio->spectrals, usage_), "voxeleb/buffer.cpp:138"));
        cmdGen.submitAndWait(cmdBufSpectral);
    }


    // fixedSpectral
    if (meshio->fixedSpectrals.size() > 0)
    {
        VkCommandBuffer cmdBufSpectral = cmdGen.createCommandBuffer();
        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        meshio->m_pFixedSpectralBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufSpectral, meshio->fixedSpectrals, usage_), "voxeleb/buffer.cpp:148"));
        cmdGen.submitAndWait(cmdBufSpectral);
    }

    if (meshio->thermals.size() > 0)
    {
        VkCommandBuffer cmdBufSpectral = cmdGen.createCommandBuffer();
        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        meshio->m_pBufferThermal = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufSpectral, meshio->thermals, usage_), "voxeleb/buffer.cpp:156"));
        cmdGen.submitAndWait(cmdBufSpectral);
    }




    // canopy
    if (meshio->canopies.size() > 0)
    {
        VkCommandBuffer cmdBufCanopy = cmdGen.createCommandBuffer();
        meshio->m_pBufferCanopy = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufCanopy, meshio->canopies, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:167"));
        cmdGen.submitAndWait(cmdBufCanopy);
    }

    // 步骤 2：体元温度初值（sunlit / shaded 两个分量，单位 K）。缺省 298.15 K；
    //         有气象节点时取起始节点气温 Ta（°C，仅接受 -100~100 °C 范围内的有限值）。
    //         地形空气廓线启用时，按体元的空气采样高度修正气温，并检查结果在 150~400 K 之内。
    // Energy-balance temperatures are prognostic state variables.  Thermal
    // material temperatures belong to the pure radiative-transfer modes and
    // must not seed or prescribe VoxelEB.  Start the nonlinear solve from the
    // air temperature of the first requested meteorological node instead.
    VkCommandBuffer cmdBufTempe = cmdGen.createCommandBuffer();
    const int initialNode = voxellstio->meteos.empty() ? 0 : std::clamp(
        voxellstio->startTimeNode, 0,
        static_cast<int>(voxellstio->meteos.size()) - 1);
    float initialTemperature = 298.15f;
    if (!voxellstio->meteos.empty()) {
        const float airTemperature = voxellstio->meteos[initialNode].Ta;
        if (std::isfinite(airTemperature)
            && airTemperature > -100.0f && airTemperature < 100.0f) {
            initialTemperature = airTemperature + 273.15f;
        }
    }
    std::vector<VoxelTempe> voxelTempes(
        n_voxel, VoxelTempe{initialTemperature, initialTemperature});
    const auto& environment = voxellstio->terrainEnvironment;
    environment.validate();
    std::vector<float> airSamplingHeights(n_voxel, 0.0f);
    std::vector<float> prescribedSoilMoistures(n_voxel, -1.0f);
    for (size_t i = 0; i < voxelio->voxellinks.size(); ++i) {
        const auto& link = voxelio->voxellinks[i];
        const float centerHeight = (link.voxelId.y + 0.5f) * voxellstio->stepsize_height;
        airSamplingHeights[i] = std::max(0.0f, centerHeight);
        if (link.instanceId < instanceio->instanceLinks.size()) {
            const auto meshId = instanceio->instanceLinks[link.instanceId].meshId;
            if (meshId < meshio->meshLinks.size()) {
                const auto& mesh = meshio->meshLinks[meshId];
                if (meshId == 0 || mesh.type == static_cast<int>(Type::SOIL)) {
                    // 2026-12-15：与逐体元水柱的列高程同一函数（voxel_ground_height.h），数值不变。
                    const float groundHeight = histream::voxeleb::voxelGroundHeightM(
                        link.voxelId.y, voxellstio->stepsize_height);
                    // Meteorological near-surface air is sampled 2 m above soil.
                    airSamplingHeights[i] = groundHeight + (voxellstio->fluid.localExchange
                        ? 0.5f * fluidSpacing : 2.0f);
                    if (environment.soilEnabled && mesh.type == static_cast<int>(Type::SOIL)) {
                        if (mesh.bioId >= meshio->soilsets.size())
                            throw std::runtime_error("TerrainEnvironment: soil material index out of range");
                        prescribedSoilMoistures[i] = environment.soilMoisture(
                            groundHeight, meshio->soilsets[mesh.bioId].SatWater);
                    }
                }
            }
        }
        if (environment.airEnabled) {
            const float localTemperature = environment.temperatureC(
                initialTemperature - 273.15f, airSamplingHeights[i]) + 273.15f;
            if (!std::isfinite(localTemperature) || localTemperature < 150.0f || localTemperature > 400.0f)
                throw std::runtime_error("TerrainEnvironment: initial air temperature outside 150..400 K");
            voxelTempes[i] = {localTemperature, localTemperature};
        }
    }
    // 2026-12-15：三维栅格参数的土壤含水量（surface_raster.h）优先于地形经验场，经验场优先于材质 smc；nodata 列保留原值。
    //   开 soilWater 时这里的值作水柱表层初值（voxeleb.cpp setupSoilWater）。未配置时不进入，逐位不变。
    if (voxellstio->surfaceRasters && voxellstio->surfaceRasters->soil()) {
        const auto raster = voxellstio->surfaceRasters->soilMoisture(
            histream::surface_raster::nodeTime(*voxellstio, initialNode), voxelio->voxellinks, instanceio->instanceLinks,
            meshio->meshLinks, &meshio->soilsets);
        for (size_t i = 0; i < raster.size() && i < prescribedSoilMoistures.size(); ++i)
            if (raster[i] >= 0.0f) prescribedSoilMoistures[i] = raster[i];
    }
    // 覆盖规则：土壤体元用配置的初始土壤温度；冠层结构类型 2/3（对应火/雾，见流体单元类型）
    // 且 fixedTemperature > 0 的体元，温度固定为该值。
    // Soil starts from the configured initial soil temperature Tsold.
    const bool hasInitialSoilTemperature = std::isfinite(voxellstio->initialSoilTemperature);
    // 沿实例索引检查网格材质，失效引用不算土壤体元。
    const auto isSoilVoxel = [&](size_t index) {
        const VoxelLink& link = voxelio->voxellinks[index];
        if (link.instanceId >= instanceio->instanceLinks.size()) return false;
        const uint32_t meshId = instanceio->instanceLinks[link.instanceId].meshId;
        return meshId < meshio->meshLinks.size()
            && meshio->meshLinks[meshId].type == static_cast<int>(Type::SOIL);
    };
    for (size_t sparseIndex = 0; sparseIndex < voxelio->voxellinks.size(); ++sparseIndex) {
        if (hasInitialSoilTemperature && isSoilVoxel(sparseIndex)) {
            voxelTempes[sparseIndex] = VoxelTempe{
                voxellstio->initialSoilTemperature, voxellstio->initialSoilTemperature};
        }
        const VoxelLink& link = voxelio->voxellinks[sparseIndex];
        if (link.instanceId >= instanceio->instanceLinks.size()) continue;
        const uint32_t meshId = instanceio->instanceLinks[link.instanceId].meshId;
        if (meshId >= meshio->meshLinks.size()) continue;
        const MeshLink& mesh = meshio->meshLinks[meshId];
        if (mesh.canopyId >= meshio->canopies.size()) continue;
        const Canopy& canopy = meshio->canopies[mesh.canopyId];
        if ((canopy.structureType == 2 || canopy.structureType == 3)
            && std::isfinite(canopy.fixedTemperature) && canopy.fixedTemperature > 0.0f) {
            voxelTempes[sparseIndex] = VoxelTempe{
                canopy.fixedTemperature, canopy.fixedTemperature};
        }
    }
    // 上传体元温度缓冲（设备本地；后续时间步在 GPU 上更新，并可作为拷贝源回读）。
    voxelio->m_pTempeBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufTempe, voxelTempes,
                                                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:257"));
    cmdGen.submitAndWait(cmdBufTempe);

    // 步骤 3：稠密流体网格。网格索引轴为 (x, y=垂直, z)：水平间距取 max(0.1, fluid.voxelSize) m，
    //         垂直范围取场景高度与输出高度中较大者；未启用流体时退化为 1×1×1。
    //         与稀疏辐射体元的对应关系由 FluidCellMeta（surfaceIndex/kind/lad）记录。
    // Dense atmospheric grid used by the fast integrated fluid solver.  The
    // radiative/energy model remains sparse; FluidCellMeta links both grids.
    const float radiativeHorizontalSpacing = std::max(0.01f, voxellstio->stepsize_surface);
    const float radiativeVerticalSpacing = std::max(0.01f, voxellstio->stepsize_height);
    const float horizontalSpacing = fluidSpacing;
    const float verticalSpacing = horizontalSpacing;
    const float fluidVerticalExtent = static_cast<float>(fluidVerticalExtentM(*voxellstio, verticalSpacing));
    voxellstio->fluidGridSize = voxellstio->fluid.enabled
        ? glm::ivec3{
            std::max(1, static_cast<int>(std::ceil(voxellstio->sceneSize_XYZ.x / horizontalSpacing))),
            std::max(1, static_cast<int>(std::ceil(fluidVerticalExtent / verticalSpacing))),
            std::max(1, static_cast<int>(std::ceil(voxellstio->sceneSize_XYZ.y / horizontalSpacing)))}
        : glm::ivec3{1, 1, 1};
    const uint64_t fluidCellCount = static_cast<uint64_t>(voxellstio->fluidGridSize.x)
        * static_cast<uint64_t>(voxellstio->fluidGridSize.y)
        * static_cast<uint64_t>(voxellstio->fluidGridSize.z);
    // D3Q19 格子玻尔兹曼每个单元存 19 个分布函数，总数需能用 32 位索引表示，否则报错。
    if (fluidCellCount == 0
        || fluidCellCount > std::numeric_limits<uint32_t>::max() / 19U) {
        throw std::runtime_error("D3Q19 fluid grid is too large for 32-bit population indexing");
    }
    if (voxellstio->fluid.enabled)
        voxellimits::requireDispatch(voxellstio->m_physicalDevice, "VoxelEB fluid", fluidCellCount, GROUP_SIZEX);
    voxellstio->fluidCellCount = fluidCellCount;
    // 记录空气采样高度的范围；启用流体时扩展到覆盖整个流体网格的垂直范围，
    // 供下面的气象节点检查（validateAirState）使用。
    if (!airSamplingHeights.empty()) {
        const auto range = std::minmax_element(airSamplingHeights.begin(), airSamplingHeights.end());
        voxellstio->terrainAirHeightRange = {*range.first, *range.second};
    }
    if (voxellstio->fluid.enabled) {
        voxellstio->terrainAirHeightRange.x = std::min(voxellstio->terrainAirHeightRange.x, 0.5f * verticalSpacing);
        voxellstio->terrainAirHeightRange.y = std::max(voxellstio->terrainAirHeightRange.y,
            (voxellstio->fluidGridSize.y - 0.5f) * verticalSpacing);
    }
    // Fail before stepping/output if any requested meteorological node would
    // prescribe invalid air temperatures anywhere in the calculation domain.
    for (int node = voxellstio->startTimeNode; node < voxellstio->endTimeNode; ++node) {
        const auto& meteo = voxellstio->meteos.at(static_cast<size_t>(node));
        environment.validateAirState(meteo.Ta, meteo.ea,
            voxellstio->terrainAirHeightRange.x, voxellstio->terrainAirHeightRange.y);
    }

    // 步骤 3.1：初始风场与格子速度换算。初始风速取起始节点风速 u（m s-1），
    //         风向分解为 (sin, 0, cos) 水平分量。
    const float direction = glm::radians(voxellstio->fluid.windDirection);
    const float initialWind = !voxellstio->meteos.empty()
        ? std::max(0.0f, voxellstio->meteos[initialNode].u) : 0.0f;
    // 格子速度上限为 0.18，入口采用更严格的 0.08；据此给整个气象序列选择固定换算比例。
    // latticeVelocityScale 为物理速度（m s-1）到格子速度的固定换算比，取遍历所有气象节点的最大风速
    // 和 fluid.maxVelocity 所需的最大值，且不小于 1。
    constexpr float latticeVelocityLimit = 0.18f;
    constexpr float inletLatticeVelocityLimit = 0.08f;
    float maximumMeteoWind = initialWind;
    for (const Meteo& meteo : voxellstio->meteos)
        maximumMeteoWind = std::max(maximumMeteoWind, std::max(0.0f, meteo.u));
    // A fixed conversion keeps already initialized populations valid when the
    // wind changes between meteorological nodes.
    const float latticeVelocityScale = std::max({
        1.0f,
        maximumMeteoWind / inletLatticeVelocityLimit,
        std::max(0.1f, voxellstio->fluid.maxVelocity) / latticeVelocityLimit});
    const float initialScalarTimeStep = std::max(0.001f, voxellstio->fluid.timeStep);
    const glm::vec4 wind{
        initialWind * std::sin(direction), 0.0f,
        initialWind * std::cos(direction), 0.0f};
    // 步骤 3.2：流体场初值。fluidVelocity：xyz 为风速 [m s-1]；
    //         fluidScalar：x=温度 [K]，z=水汽压（气象 ea，缺省 15 hPa），y、w 初值为 0；
    //         启用地形空气廓线时，按单元中心高度给温度和水汽赋垂直分布。
    std::vector<glm::vec4> fluidVelocity(static_cast<size_t>(fluidCellCount), wind);
    std::vector<glm::vec4> fluidScalar(
        static_cast<size_t>(fluidCellCount),
        glm::vec4(initialTemperature, 0.0f,
                  !voxellstio->meteos.empty() ? voxellstio->meteos[initialNode].ea : 15.0f,
                  0.0f));
    std::vector<FluidCellMeta> fluidMeta(static_cast<size_t>(fluidCellCount));
    if (environment.airEnabled) {
        const float referenceVapor = fluidScalar.front().z;
        for (int y = 0; y < voxellstio->fluidGridSize.y; ++y) {
            const float height = (y + 0.5f) * verticalSpacing;
            const float temperature = environment.temperatureC(initialTemperature - 273.15f, height);
            if (!std::isfinite(temperature) || temperature < -123.15f || temperature > 126.85f)
                throw std::runtime_error("TerrainEnvironment: fluid initial temperature outside 150..400 K");
            const float vapor = environment.vaporHpa(
                referenceVapor, height, temperature);
            for (int z = 0; z < voxellstio->fluidGridSize.z; ++z)
                for (int x = 0; x < voxellstio->fluidGridSize.x; ++x) {
                    const size_t i = static_cast<size_t>(x) + static_cast<size_t>(voxellstio->fluidGridSize.x)
                        * (z + static_cast<size_t>(voxellstio->fluidGridSize.z) * y);
                    fluidScalar[i].x = temperature + 273.15f;
                    fluidScalar[i].z = vapor;
                }
        }
    }
    const size_t horizontalCellCount = static_cast<size_t>(voxellstio->fluidGridSize.x)
        * static_cast<size_t>(voxellstio->fluidGridSize.z);
    std::vector<int> buildingTop(horizontalCellCount, -1);
    std::vector<int> buildingSurface(horizontalCellCount, -1);

    // denseIndex：稠密网格线性索引 x + nx·(z + nz·y)；越界返回 -1。
    const auto denseIndex = [&](int x, int y, int z) -> int64_t {
        if (x < 0 || y < 0 || z < 0 || x >= voxellstio->fluidGridSize.x
            || y >= voxellstio->fluidGridSize.y || z >= voxellstio->fluidGridSize.z) return -1;
        return static_cast<int64_t>(x) + static_cast<int64_t>(voxellstio->fluidGridSize.x)
            * (static_cast<int64_t>(z) + static_cast<int64_t>(voxellstio->fluidGridSize.z) * y);
    };
    // mappedRange：把稀疏体元的 [i·s, (i+1)·s) 区间映射到流体网格的索引闭区间 [first, last]；
    // 与网格无交集时返回空区间 {1, 0}；±1e-5 的容差避免边界浮点误差多算一格。
    const auto mappedRange = [](int sourceIndex, float sourceSpacing,
                                float targetSpacing, int targetCount) {
        const float lower = static_cast<float>(sourceIndex) * sourceSpacing;
        const float upper = static_cast<float>(sourceIndex + 1) * sourceSpacing;
        if (upper <= 0.0f || lower >= static_cast<float>(targetCount) * targetSpacing)
            return std::pair<int, int>{1, 0};
        const int first = std::max(0, static_cast<int>(std::floor(lower / targetSpacing + 1e-5f)));
        const int last = std::min(targetCount - 1,
            static_cast<int>(std::ceil(upper / targetSpacing - 1e-5f)) - 1);
        return std::pair<int, int>{first, last};
    };
    // 单元类型优先级：固体(1) > 火/雾(3、4) > 植被(2) > 空气(0)；多个体元落入同一流体单元时
    // 取优先级高者（相同时后者覆盖，植被的 lad 取最大值）。
    const auto kindPriority = [](int kind) {
        if (kind == 1) return 4;
        if (kind == 3 || kind == 4) return 3;
        if (kind == 2) return 2;
        return 0;
    };
    // 步骤 3.3：把稀疏辐射体元映射到稠密流体网格，填 fluidMeta（surfaceIndex、kind、lad）。
    //         kind：0 空气、1 固体、2 植被、3 火、4 雾；植被叶面积密度 lad = LAI / max(垂直间距, 冠高)。
    for (size_t sparseIndex = 0; sparseIndex < voxelio->voxellinks.size(); ++sparseIndex) {
        const VoxelLink& link = voxelio->voxellinks[sparseIndex];
        int kind = 1;
        float lad = 0.0f;
        int canopyStructure = 1;
        bool building = false;
        if (link.instanceId >= 0 && link.instanceId < static_cast<int>(instanceio->instanceLinks.size())) {
            const int meshId = instanceio->instanceLinks[link.instanceId].meshId;
            if (meshId >= 0 && meshId < static_cast<int>(meshio->meshLinks.size())) {
                const MeshLink& mesh = meshio->meshLinks[meshId];
                building = mesh.type == static_cast<int>(Type::BUILDING);
                // Background DEM voxels represent only the topmost soil cell.
                // Fill their columns too, so terrain interior cannot become air.
                building = building || ((environment.airEnabled || environment.soilEnabled) && meshId == 0);
                if (mesh.type == static_cast<int>(Type::VEGETATION)) {
                    canopyStructure = 0;
                    if (mesh.canopyId >= 0 && mesh.canopyId < static_cast<int>(meshio->canopies.size())) {
                        const Canopy& canopy = meshio->canopies[mesh.canopyId];
                        canopyStructure = canopy.structureType;
                        lad = std::max(0.0f, canopy.lai /
                            std::max(radiativeVerticalSpacing, canopy.height));
                    }
                    // 冠层结构类型 → 流体单元类型：1→固体(1)，2→火(3)，3→雾(4)，其余（含 0）→植被(2)。
                    kind = canopyStructure == 1 ? 1
                        : canopyStructure == 2 ? 3
                        : canopyStructure == 3 ? 4 : 2;
                }
            }
        }
        const glm::ivec3 id = link.voxelId;
        const auto rangeX = mappedRange(id.x, radiativeHorizontalSpacing,
                                        horizontalSpacing, voxellstio->fluidGridSize.x);
        const auto rangeZ = mappedRange(id.z, radiativeHorizontalSpacing,
                                        horizontalSpacing, voxellstio->fluidGridSize.z);
        if (rangeX.first > rangeX.second || rangeZ.first > rangeZ.second) continue;
        // 垂直序号为负的体元只为底层格点补填尚未设置的 surfaceIndex，
        // 不参与固体/植被分类。
        if (id.y < 0) {
            for (int z = rangeZ.first; z <= rangeZ.second; ++z)
                for (int x = rangeX.first; x <= rangeX.second; ++x) {
                    const int64_t air = denseIndex(x, 0, z);
                    if (air >= 0 && fluidMeta[air].surfaceIndex < 0)
                        fluidMeta[air].surfaceIndex = static_cast<int>(sparseIndex);
                }
            continue;
        }
        const auto rangeY = mappedRange(id.y, radiativeVerticalSpacing,
                                        verticalSpacing, voxellstio->fluidGridSize.y);
        if (rangeY.first > rangeY.second) continue;
        for (int y = rangeY.first; y <= rangeY.second; ++y)
            for (int z = rangeZ.first; z <= rangeZ.second; ++z)
                for (int x = rangeX.first; x <= rangeX.second; ++x) {
                    const int64_t cell = denseIndex(x, y, z);
                    FluidCellMeta& target = fluidMeta[cell];
                    if (kindPriority(kind) >= kindPriority(target.kind)) {
                        target = {static_cast<int>(sparseIndex), kind,
                                  kind == 2 ? std::max(target.lad, lad) : lad, 0.0f};
                    }
                    if (target.kind == 1) fluidVelocity[cell] = glm::vec4(0.0f);
                    if (building) {
                        const size_t column = static_cast<size_t>(x)
                            + static_cast<size_t>(voxellstio->fluidGridSize.x)
                            * static_cast<size_t>(z);
                        if (y >= buildingTop[column]) {
                            buildingTop[column] = y;
                            buildingSurface[column] = static_cast<int>(sparseIndex);
                        }
                    }
                }
    }
    // Imported building OBJ files usually provide walls and roofs but no
    // explicit volumetric interior. Fill every roof/wall footprint column
    // down to the ground so indoor cells are solid, not simulated outdoor air.
    for (int z = 0; z < voxellstio->fluidGridSize.z; ++z)
        for (int x = 0; x < voxellstio->fluidGridSize.x; ++x) {
            const size_t column = static_cast<size_t>(x)
                + static_cast<size_t>(voxellstio->fluidGridSize.x) * static_cast<size_t>(z);
            const int top = std::min(buildingTop[column], voxellstio->fluidGridSize.y - 1);
            if (top < 0) continue;
            for (int y = 0; y <= top; ++y) {
                const int64_t cell = denseIndex(x, y, z);
                fluidMeta[cell] = {buildingSurface[column], 1, 0.0f, 0.0f};
                fluidVelocity[cell] = glm::vec4(0.0f);
            }
        }
    // Expose solid surface temperatures to neighbouring air cells without
    // turning those cells into solids themselves.
    const glm::ivec3 neighbours[] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (int y = 0; y < voxellstio->fluidGridSize.y; ++y)
        for (int z = 0; z < voxellstio->fluidGridSize.z; ++z)
            for (int x = 0; x < voxellstio->fluidGridSize.x; ++x) {
                const int64_t cell = denseIndex(x, y, z);
                if (fluidMeta[cell].kind != 1 || fluidMeta[cell].surfaceIndex < 0) continue;
                for (const glm::ivec3& offset : neighbours) {
                    const int64_t adjacent = denseIndex(x + offset.x, y + offset.y, z + offset.z);
                    if (adjacent >= 0 && fluidMeta[adjacent].kind == 0
                        && fluidMeta[adjacent].surfaceIndex < 0)
                        fluidMeta[adjacent].surfaceIndex = fluidMeta[cell].surfaceIndex;
                }
            }

    // 步骤 3.4：D3Q19 格子：19 个离散速度方向 c_i 及其权重 w_i（静止 1/3，6 个轴向 1/18，12 个对角 1/36）。
    constexpr std::array<std::array<int, 3>, 19> latticeDirections{{
        {{0,0,0}}, {{1,0,0}}, {{-1,0,0}}, {{0,1,0}}, {{0,-1,0}},
        {{0,0,1}}, {{0,0,-1}}, {{1,1,0}}, {{-1,-1,0}}, {{1,-1,0}},
        {{-1,1,0}}, {{1,0,1}}, {{-1,0,-1}}, {{1,0,-1}}, {{-1,0,1}},
        {{0,1,1}}, {{0,-1,-1}}, {{0,1,-1}}, {{0,-1,1}}
    }};
    constexpr std::array<float, 19> latticeWeights{{
        1.0f / 3.0f,
        1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
        1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f
    }};
    if (fluidCellCount > std::numeric_limits<size_t>::max() / 19U) {
        throw std::runtime_error("D3Q19 fluid grid exceeds host address space");
    }
    std::vector<float> fluidLbm(static_cast<size_t>(fluidCellCount) * 19U);
    std::vector<float> fluidDensity(static_cast<size_t>(fluidCellCount), 1.0f);
    for (size_t cell = 0; cell < static_cast<size_t>(fluidCellCount); ++cell) {
        glm::vec3 latticeVelocity = fluidMeta[cell].kind == 1
            ? glm::vec3(0.0f)
            : glm::vec3(fluidVelocity[cell]) / latticeVelocityScale;
        const float speed = glm::length(latticeVelocity);
        if (speed > latticeVelocityLimit) {
            latticeVelocity *= latticeVelocityLimit / speed;
        }
        // 平衡态分布（密度 ρ=1）：f_i = w_i·[1 + 3 c_i·u + 4.5 (c_i·u)² − 1.5 |u|²]；
        // 固体单元速度取 0；速度超过 latticeVelocityLimit 时按比例缩回。
        const float velocitySquared = glm::dot(latticeVelocity, latticeVelocity);
        for (size_t direction = 0; direction < latticeDirections.size(); ++direction) {
            const auto& c = latticeDirections[direction];
            const float cu = static_cast<float>(c[0]) * latticeVelocity.x
                + static_cast<float>(c[1]) * latticeVelocity.y
                + static_cast<float>(c[2]) * latticeVelocity.z;
            fluidLbm[cell * 19U + direction] = latticeWeights[direction]
                * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * velocitySquared);
        }
    }

    // 步骤 3.5：速度、标量和分布各建 A/B 两份。普通步将 B 复制回 A，周期步的分布交替读写；
    //         另有单元元数据与密度缓冲。
    const VkBufferUsageFlags fluidUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // 为一组流体初值分配设备缓冲并同步完成上传。
    auto createFluidVector = [&](const auto& values) {
        VkCommandBuffer command = cmdGen.createCommandBuffer();
        auto buffer = std::make_shared<nvvk::Buffer>(
            checkedBuffer(m_pAlloc->createBuffer(command, values, fluidUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:546"));
        cmdGen.submitAndWait(command);
        return buffer;
    };
    voxellstio->m_pFluidVelocityA = createFluidVector(fluidVelocity);
    voxellstio->m_pFluidVelocityB = createFluidVector(fluidVelocity);
    voxellstio->m_pFluidScalarA = createFluidVector(fluidScalar);
    voxellstio->m_pFluidScalarB = createFluidVector(fluidScalar);
    voxellstio->m_pFluidMeta = createFluidVector(fluidMeta);
    voxellstio->m_pFluidLbmA = createFluidVector(fluidLbm);
    voxellstio->m_pFluidLbmB = createFluidVector(fluidLbm);
    voxellstio->m_pFluidDensity = createFluidVector(fluidDensity);

    // 步骤 3.6：填写并上传流体参数 uniform（FluidParameters，见 shared/histream/structs_cg.h）：
    //         网格尺寸/开关、间距与时间步、环境风与温度、物理系数、源项、耦合间距、地形廓线。
    voxellstio->fluidParameters.grid = glm::ivec4(
        voxellstio->fluidGridSize, voxellstio->fluid.enabled ? 1 : 0);
    voxellstio->fluidParameters.spacingTime = glm::vec4(
        horizontalSpacing, verticalSpacing, horizontalSpacing, initialScalarTimeStep);
    voxellstio->fluidParameters.ambientWind = glm::vec4(
        wind.x, wind.y, wind.z, initialTemperature);
    voxellstio->fluidParameters.physics = glm::vec4(
        voxellstio->fluid.buoyancy, voxellstio->fluid.dragCoefficient,
        voxellstio->fluid.thermalCoupling, voxellstio->fluid.diffusivity);
    voxellstio->fluidParameters.sources = glm::vec4(
        voxellstio->fluid.smokeEmission,
        latticeVelocityLimit,
        voxellstio->fluid.maxVelocity, latticeVelocityScale);
    voxellstio->fluidParameters.couplingSpacing = glm::vec4(
        radiativeHorizontalSpacing, radiativeVerticalSpacing,
        radiativeHorizontalSpacing, environment.soilEnabled ? 1.0f : 0.0f);
    voxellstio->fluidParameters.heightProfile = glm::vec4(
        environment.airEnabled ? 1.0f : 0.0f, environment.temperatureLapseRate,
        environment.referenceHeight, environment.vaporScaleHeight);
    voxellstio->fluidParameters.localExchange = glm::vec4(
        voxellstio->fluid.localExchange ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
    // 2026-12-05（审阅 C6）：LBM 松弛时间 τ = 0.5 + 3ν_lat 在着色器里被限到 [0.52, 1.95]（稳定性）。限幅生效时，
    // 实际粘度与配置的 fluid.diffusivity 不同（缺省参数下约 11 倍），原先没有任何标注。这里按着色器同式算出，
    // 生效时告警一次，并记进流体切片元数据（relaxationTime）。不改变计算。
    // 增强流体风的松弛时间由 fluid_lbm_periodic.comp 的常数与 Smagorinsky 模型给出，不用 fluid.diffusivity。
    voxellstio->fluidStep = 0;
    if (voxellstio->fluid.enabled && voxellstio->fluid.enhanced) {
        voxellstio->fluidRelaxationRequested = voxellstio->fluidRelaxationUsed = 0.503f;
    } else if (voxellstio->fluid.enabled) {
        const float latticeViscosity = std::max(voxellstio->fluid.diffusivity, 0.0f)
            / std::max(latticeVelocityScale * horizontalSpacing, 0.001f);
        voxellstio->fluidRelaxationRequested = 0.5f + 3.0f * latticeViscosity;
        voxellstio->fluidRelaxationUsed = std::clamp(voxellstio->fluidRelaxationRequested, 0.52f, 1.95f);
        if (voxellstio->fluidRelaxationUsed != voxellstio->fluidRelaxationRequested) {
            const float ratio = (voxellstio->fluidRelaxationUsed - 0.5f) / std::max(voxellstio->fluidRelaxationRequested - 0.5f, 1.0e-9f);
            std::cerr << "voxeleb: warning: LBM relaxation time " << voxellstio->fluidRelaxationRequested
                      << " is outside the stable range [0.52, 1.95] and is clamped to " << voxellstio->fluidRelaxationUsed
                      << "; the effective air viscosity is " << ratio << " times fluid.diffusivity (wind field smoother/rougher than configured)\n";
        }
    }
    VkCommandBuffer fluidParameterCommand = cmdGen.createCommandBuffer();
    voxellstio->m_pFluidParameters = std::make_shared<nvvk::Buffer>(
        checkedBuffer(m_pAlloc->createBuffer(fluidParameterCommand, sizeof(FluidParameters),
            &voxellstio->fluidParameters,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT), "voxeleb/buffer.cpp:584"));
    cmdGen.submitAndWait(fluidParameterCommand);


    // 步骤 4：场景几何缓冲：每个 primMesh 的顶点/索引缓冲（带设备地址，供 BLAS 构建与着色器读取），
    //          然后是 meshLink、实例链接、体元链接/六面体/NanoVDB 数据。
    ///--------------------------------------------------------------------
    ///  Scene properties
    ///--------------------------------------------------------------------
    // obj models buffer
    // 代理几何顶点格式由 control.voxelProxyGeometry 或 STREAM_ENGINE_VOXEL_PROXY 选择，见 shared/geometry/proxymesh.h。
    const int proxyMode = voxelflags::proxyMode(voxellstio->voxelFlags);
    if (stream_engine::environment("STREAM_ENGINE_VOXEL_PROXY_STATS"))
        std::cout << "PROXY_GEOMETRY\tmodel=VoxelEB\tmode=" << proxymesh::modeName(proxyMode) << std::endl;
    for (int kmodel = 0; kmodel < meshio->primMeshes.size(); kmodel++)
    {
        if (proxyMode != voxelflags::kProxyFull)
        {
            meshio->m_bufferMeshes.emplace_back(proxymesh::uploadPositionMesh(
                *m_pAlloc, voxellstio->m_physicalDevice, m_device, m_queue.familyIndex, m_queue.queue,
                "VoxelEB", static_cast<size_t>(kmodel), meshio->primMeshes[kmodel], proxyMode));
            continue;
        }
        // Legacy 44-byte vertices: both buffers and their same-size staging buffers must fit one allocation.
        proxymesh::requireFullMeshFits(voxellstio->m_physicalDevice, "VoxelEB", static_cast<size_t>(kmodel), meshio->primMeshes[kmodel]);
        nvvk::CommandPool cmdBufGet(m_device, m_queue.familyIndex, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, m_queue.queue);
        VkCommandBuffer cmdBufModel = cmdBufGet.createCommandBuffer();
        MeshBuffer model;
        model.nbVertices = static_cast<uint32_t>(meshio->primMeshes[kmodel].nVertices);
        model.nbIndices = static_cast<uint32_t>(meshio->primMeshes[kmodel].nIndices);

        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        model.vertexBuffer =
                checkedBuffer(m_pAlloc->createBuffer(cmdBufModel, meshio->primMeshes[kmodel].vertices, usage_), "voxeleb/buffer.cpp:620");

        usage_ = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        model.indexBuffer =
                checkedBuffer(m_pAlloc->createBuffer(cmdBufModel, meshio->primMeshes[kmodel].indices, usage_), "voxeleb/buffer.cpp:625");
        cmdBufGet.submitAndWait(cmdBufModel);
        m_pAlloc->finalizeAndReleaseStaging();
        meshio->m_bufferMeshes.emplace_back(model);
    }

    // modelLink
    VkCommandBuffer cmdBufModelLink = cmdGen.createCommandBuffer();
    for (int kmodel = 0; kmodel < meshio->primMeshes.size(); kmodel++)
    {
        meshio->meshLinks[kmodel].vertexAddress = nvvk::getBufferDeviceAddress(m_device, meshio->m_bufferMeshes[kmodel].vertexBuffer.buffer);
        meshio->meshLinks[kmodel].indexAddress = meshio->m_bufferMeshes[kmodel].indexed
            ? nvvk::getBufferDeviceAddress(m_device, meshio->m_bufferMeshes[kmodel].indexBuffer.buffer) : 0;
    }
    meshio->m_pBufferMeshLink = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufModelLink, meshio->meshLinks, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:639"));
    cmdGen.submitAndWait(cmdBufModelLink);


    // instance link
    if (instanceio->instanceLinks.size() > 0)
    {
        VkCommandBuffer cmdBufInstanceLink = cmdGen.createCommandBuffer();
        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        instanceio->m_pBufferInstanceLink = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufInstanceLink, instanceio->instanceLinks, usage_), "voxeleb/buffer.cpp:648"));
        cmdGen.submitAndWait(cmdBufInstanceLink);
    }

    // voxelLink and nano
    if (voxelio->nanoHandle.size() > 0)
    {
        // voxel link; ps: this is not voxel intance link, but the voxel link
        VkCommandBuffer cmdBufVoxelLink = cmdGen.createCommandBuffer();
        VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        voxelio->m_pVoxelLinkBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufVoxelLink, voxelio->voxellinks, usage_), "voxeleb/buffer.cpp:658"));
        cmdGen.submitAndWait(cmdBufVoxelLink);

        if (voxelio->voxelHexs.empty()) voxelio->voxelHexs.emplace_back();
        VkCommandBuffer cmdBufVoxelHex = cmdGen.createCommandBuffer();
        voxelio->m_pVoxelHexBuffer = std::make_shared<nvvk::Buffer>(
            checkedBuffer(m_pAlloc->createBuffer(cmdBufVoxelHex, voxelio->voxelHexs, usage_), "voxeleb/buffer.cpp:664"));
        cmdGen.submitAndWait(cmdBufVoxelHex);

        // voxel Nano
        VkCommandBuffer cmdBufVoxelNano = cmdGen.createCommandBuffer();
        voxelio->m_pVoxelNanoBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufVoxelNano, voxelio->nanoHandle.size(), voxelio->nanoHandle.data(),
                                                                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:669"));
        cmdGen.submitAndWait(cmdBufVoxelNano);
    }


    // 步骤 5：用前面的网格与实例构建加速结构（BLAS/TLAS）。
    ///--------------------------------------------------------------------
    ///  Accelerate properties
    ///--------------------------------------------------------------------
    m_pAccelStruct->m_physicalDevice = voxellstio->m_physicalDevice;  // explicit BLAS size checks (voxel modes only)
    m_pAccelStruct->m_modelName = "VoxelEB";
    m_pAccelStruct->createAccelStruct(m_device,meshio,instanceio);

    // 步骤 6：观测/光源几何缓冲：传感器、光源 uniform；波长、大气条件存储缓冲；再建体元方向缓冲。
    ///--------------------------------------------------------------------
    ///  geometry properties
    ///--------------------------------------------------------------------
    VkCommandBuffer cmdBufSensor = cmdGen.createCommandBuffer();
    voxellstio->m_pBufferSensor = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufSensor, sizeof(SensorMatrix), &voxellstio->sensor,
                                                                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/buffer.cpp:689"));
    cmdGen.submitAndWait(cmdBufSensor);

//    VkCommandBuffer cmdBufWaveInds = cmdGen.createCommandBuffer();
//    raytracingio->m_pBufferWaveInds = std::make_shared<nvvk::Buffer>(m_pAlloc->createBuffer(cmdBufWaveInds, raytracingio->sensorWavelengthInds, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
//    cmdGen.submitAndWait(cmdBufWaveInds);

    VkCommandBuffer cmdBufLight = cmdGen.createCommandBuffer();
    voxellstio->m_pBufferLight = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufLight, sizeof(LightSet), &voxellstio->light,
                                                                                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/buffer.cpp:698"));
    cmdGen.submitAndWait(cmdBufLight);

    // sensor wave
    if (voxellstio->waves.size() > 0)
    {
        VkCommandBuffer cmdBufWave = cmdGen.createCommandBuffer();
        voxellstio->m_pBufferWave = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufWave, voxellstio->waves, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:706"));
        cmdGen.submitAndWait(cmdBufWave);
    }

    // meteo and aero
    if (voxellstio->atomconds.size() > 0)
    {
        VkCommandBuffer cmdBufWave = cmdGen.createCommandBuffer();
        voxellstio->m_pBufferAtomcond = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufWave, voxellstio->atomconds, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:714"));
        cmdGen.submitAndWait(cmdBufWave);
    }

    // dir
    VkCommandBuffer cmdBufDir = cmdGen.createCommandBuffer();
    std::vector<VoxelDir> voxelDirs(n_voxel, VoxelDir{0, 1});
    voxelio->m_pDirBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufDir, voxelDirs,
                                                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:721"));
    cmdGen.submitAndWait(cmdBufDir);

    // 步骤 7：体元辐射场缓冲：先清零，并把设备地址写入推送常量供着色器直接引用。
    // rads
    VkCommandBuffer cmdBufRads = cmdGen.createCommandBuffer();
    // Radiance field (N x DIFFUSENUM VoxelRad) followed by the per-direction
    // sky gap transmittance (N x DIFFUSENUM floats) that lets later spectral
    // groups reuse the first group's uncollided-sky trace
    // (voxelrad_scattering_VNIR.comp stage 4), then the optical image's
    // multiple-scattering environment (N x n_wave floats,
    // shader/voxeleb/image_environment.glsl). The shaders address the buffer by
    // device address with 64-bit element indices (shader/voxel_radindex.glsl), so the
    // former 2^32-entry limit (44.7 M voxels, silently wrapping the sky cache and
    // dropping the environment slots) is gone; only the available VRAM limits it.
    // (voxelflags::testRadianceVoxels: test knob that pretends a larger voxel count for the layout, normally == n_voxel.)
    const VkDeviceSize layoutVoxels = static_cast<VkDeviceSize>(voxelflags::testRadianceVoxels(n_voxel));
    const VkDeviceSize environmentFloats =
        layoutVoxels * static_cast<VkDeviceSize>(std::max(voxellstio->n_wave, 0));
    const bool imageEnvironment = environmentFloats > 0;
    voxellstio->setting.imageEnvironment = imageEnvironment ? 1 : 0;
    // 总字节数 = 辐射场 + 各方向天空间隙透射率 + （可选）图像多次散射环境；
    // 环境部分每个 VoxelRad 容纳 2 个 float，故按 (n+1)/2 个条目计。
    const VkDeviceSize radianceBytes = layoutVoxels * DIFFUSENUM * sizeof(VoxelRad)
        + layoutVoxels * DIFFUSENUM * sizeof(float)
        + (imageEnvironment ? (environmentFloats + 1) / 2 * sizeof(VoxelRad) : 0);
    auto& radianceAllocator = voxellstio->m_radianceAllocator;
    // 辐射场使用独立分配器，分配器由 VoxelebIO 持有并随场景释放。
    radianceAllocator = std::make_unique<nvvk::ResourceAllocatorDedicated>(
        m_device, voxellstio->m_physicalDevice);
    // 将辐亮度布局、失败原因与缩减场景的建议合成分配异常。
    const auto radianceFailure = [&](const std::string& reason) {
        return std::runtime_error("VoxelEB: cannot allocate the radiance buffer for " + voxellimits::grouped(static_cast<uint64_t>(layoutVoxels))
            + " voxels (" + voxellimits::grouped(radianceBytes) + " bytes, "
            + std::to_string(radianceBytes / std::max<VkDeviceSize>(layoutVoxels, 1))
            + " B per voxel at n_wave=" + std::to_string(std::max(voxellstio->n_wave, 0)) + "): " + reason
            + ". Reduce the scene size, the voxel count or the number of sensor bands.");
    };
    try {
        voxelio->m_pRadsBuffer = std::make_shared<nvvk::Buffer>(radianceAllocator->createBuffer(
            // 2026-12-17：加 TRANSFER_SRC / DST（vkCmdFillBuffer 清零本就需要 DST；control.voxelSensitivity 快照成像环境区）。
            radianceBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    } catch (const std::exception& error) {
        throw radianceFailure(error.what());
    }
    if (!voxelio->m_pRadsBuffer->buffer) throw radianceFailure("the allocation returned no buffer (out of device memory)");
    vkCmdFillBuffer(cmdBufRads, voxelio->m_pRadsBuffer->buffer, 0, radianceBytes, 0);
    cmdGen.submitAndWait(cmdBufRads);
    voxellstio->setting.radianceAddress =
        nvvk::getBufferDeviceAddress(m_device, voxelio->m_pRadsBuffer->buffer);
    if (!voxellstio->setting.radianceAddress) throw std::runtime_error("Voxel radiance device address is null");
    std::cout << "RADIANCE_BUFFER\tbytes=" << radianceBytes
              << "\timageEnvironment=" << voxellstio->setting.imageEnvironment
              << "\taddress=" << voxellstio->setting.radianceAddress << std::endl;

    {
        // 短波散射/太阳可见性诊断缓冲（统计块位于 kSolarVisibilityStatsOffset 之后），
        // 地址同样写入推送常量。
        constexpr VkDeviceSize statsBytes =
            kSolarVisibilityStatsOffset + sizeof(SolarVisibilityStats);
        voxellstio->m_pScatteringStats = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(
            statsBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:782"));
        if (!voxellstio->m_pScatteringStats->buffer) {
            throw std::runtime_error("Cannot allocate shortwave scattering diagnostics");
        }
        voxellstio->setting.scatteringStatsAddress = nvvk::getBufferDeviceAddress(
            m_device, voxellstio->m_pScatteringStats->buffer);
        if (!voxellstio->setting.scatteringStatsAddress) {
            throw std::runtime_error("Shortwave scattering diagnostics address is null");
        }
    }

    // （步骤 7 续）净辐射 VoxelNetRad 与 PAR 吸收量 VoxelPnet 缓冲，逐体元，初值全为 0。
    // netRad
    VkCommandBuffer cmdBufNetRad = cmdGen.createCommandBuffer();
    std::vector<VoxelNetRad> voxelNetRads(n_voxel, VoxelNetRad{0, 0, 0, 0});
    voxelio->m_pNetRadBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufNetRad, voxelNetRads,
                                                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:800"));
    cmdGen.submitAndWait(cmdBufNetRad);

    // pnet
    VkCommandBuffer cmdBufPnet = cmdGen.createCommandBuffer();
    std::vector<VoxelPnet> voxelPnets(n_voxel, VoxelPnet{0, 0});
    voxelio->m_pPnetBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufPnet, voxelPnets,
                                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:808"));
    cmdGen.submitAndWait(cmdBufPnet);

// 步骤 8：气动参数（aeroconds）。
///--------------------------------------------------------------------
    ///  aero properties
    ///--------------------------------------------------------------------
    // aero
    auto cmdBufAero = cmdGen.createCommandBuffer();
    voxellstio->m_pBufferAero = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufAero, voxellstio->aeroconds,
                                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:819"));
    cmdGen.submitAndWait(cmdBufAero);

    // 步骤 9：气象 uniform（当前节点 k_node 的 Meteo）与体元空气动力学阻抗 Raa 缓冲（初值 0）。
    ///--------------------------------------------------------------------
    ///  meteo properties
    ///--------------------------------------------------------------------
    // meteo
    auto cmdBufMeteo = cmdGen.createCommandBuffer();
    uint32_t size = sizeof(Meteo);
    // voxellstio->m_pMeteoBuffer = std::make_shared<nvvk::Buffer>(m_pAlloc->createBuffer(cmdBufMeteo,sizeof(Meteo), &voxellstio->meteos[voxellstio->k_node],
    //                                                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    //                                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    voxellstio->m_pMeteoBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufMeteo,sizeof(Meteo), &voxellstio->meteos[voxellstio->k_node],
                                                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:834"));

    cmdGen.submitAndWait(cmdBufMeteo);



    // surfL
//    VkCommandBuffer cmdBufSurfL = cmdGen.createCommandBuffer();
//    VkBufferUsageFlags usage_ = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
//    voxelio->m_pSurfLBuffer = std::make_shared<nvvk::Buffer>(m_pAlloc->createBuffer(cmdBufSurfL, voxelio->surfLs, usage_));
//    cmdGen.submitAndWait(cmdBufSurfL);

    // raa
    VkCommandBuffer cmdBufRaa = cmdGen.createCommandBuffer();
    std::vector<VoxelRaa> voxelRaas(n_voxel, VoxelRaa{0});
    if (voxellstio->urbanCanyon || voxellstio->urbanCanyon.automatic) initializeUrbanSurfaces(*voxellstio, voxelRaas);
    voxelio->m_pRaaBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufRaa, voxelRaas,
                                                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:851"));
    cmdGen.submitAndWait(cmdBufRaa);

    // 步骤 10：生物参数（叶片、土壤、水体参数表）与体元叶面空气状态 VoxelAir、表面阻抗 Rss。
    ///--------------------------------------------------------------------
    ///  bio properties
    ///--------------------------------------------------------------------
    auto cmdBufBio = cmdGen.createCommandBuffer();
    // leafBio
    meshio->m_pLeafBioBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufBio, meshio->leafbios, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:862"));
    // soilSet
    meshio->m_pSoilSetBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufBio, meshio->soilsets, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:864"));
    // waterSet
    meshio->m_pWaterSetBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufBio, meshio->watersets, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), "voxeleb/buffer.cpp:866"));
    // air
    // 叶面空气状态初值：cs = Ca、ci = 0.7·Ca（ppm），es = ea（hPa），向阳/背阴相同；
    // 再叠加地形环境给出的 CO2 超额 co2ExcessPpm（cs 全加，ci 按 0.7 倍加）。
    // 说明：取起始气象节点 initialNode，与前面的温度初值、风速、水汽压初值使用同一节点
    //       （此前误取第 0 个节点，startTimeNode ≠ 0 时与温度初值不一致，2026-11-25 修正；
    //       实测改后输出逐字节不变：es、cs 在 evapo 每轮迭代中按当前节点气象重写，初值未见影响）。
    const Meteo& firstMeteo = voxellstio->meteos[initialNode];
    const VoxelAir initialAir{{firstMeteo.Ca, firstMeteo.Ca},
                              {0.7f * firstMeteo.Ca, 0.7f * firstMeteo.Ca},
                              {firstMeteo.ea, firstMeteo.ea}};
    std::vector<VoxelAir> voxelair(n_voxel, initialAir);
    for (size_t i = 0; i < voxelair.size(); ++i) {
        voxelair[i].heightM = airSamplingHeights[i];
        voxelair[i].soilMoisture = prescribedSoilMoistures[i];
        voxelair[i].co2ExcessPpm = environment.co2ExcessPpm(airSamplingHeights[i]);
        for (int state = 0; state < 2; ++state) {
            voxelair[i].cs[state] += voxelair[i].co2ExcessPpm;
            voxelair[i].ci[state] += 0.7f * voxelair[i].co2ExcessPpm;
        }
        if (environment.airEnabled) {
            const auto& meteo = voxellstio->meteos[initialNode];
            const float temperature = environment.temperatureC(meteo.Ta, airSamplingHeights[i]);
            const float vapor = environment.vaporHpa(meteo.ea, airSamplingHeights[i], temperature);
            voxelair[i].es[0] = voxelair[i].es[1] = vapor;
        }
    }
    // voxelio->m_pAirBuffer = std::make_shared<nvvk::Buffer>(m_pAlloc->createBuffer(cmdBufBio, voxelair,
    //                                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    //                                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    // 2026-12-15：加 TRANSFER_SRC（downloadVoxelState 与逐体元土壤水柱每节点读回、改写 soilMoisture/waterLimit/rootStress）。
    voxelio->m_pAirBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufBio, voxelair,
                                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:896"));
    cmdGen.submitAndWait(cmdBufBio);

    // rss: 300 s/m is the physiology's default start when no previous value exists.
    VkCommandBuffer cmdBufRss = cmdGen.createCommandBuffer();
    std::vector<VoxelRss> voxelRsss(n_voxel, VoxelRss{300.0f, 300.0f});
    voxelio->m_pRssBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufRss, voxelRsss,
                                                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:904"));
    cmdGen.submitAndWait(cmdBufRss);

    // 步骤 11：蒸散/能量平衡状态：热通量 VoxelHeatflux（清零）、土壤温度历史 TLAST、
    //          土壤方法 1 的长历史记忆缓冲、能量平衡统计状态 EBState。
    ///--------------------------------------------------------------------
    ///  Evapo properties
    ///--------------------------------------------------------------------
    auto cmdBufEvapo = cmdGen.createCommandBuffer();
    // flux
    voxelio->m_pFluxBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(static_cast<size_t>(n_voxel) * sizeof(VoxelHeatflux),
                                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:916"));
    if (!voxelio->m_pFluxBuffer->buffer) throw std::runtime_error("Cannot allocate voxel flux buffer");
    vkCmdFillBuffer(cmdBufEvapo, voxelio->m_pFluxBuffer->buffer, 0, VK_WHOLE_SIZE, 0);
    // tLast
    // TLAST 初值（单位 °C）：每体元 TLAST_STRIDE 个槽（2026-12-08 公式统一 §1.17：方法 2 土柱 17 层到 3 m）。
    // 表面温度：土壤体元用 initialSoilTemperature，否则用初始气温；
    // 深层温度：方法 2 土壤取该土壤集的 Tsoil（仅接受 -100~100 °C 的有限值），否则等于表面温度。
    // 方法 2：按单元中心深度 / 3 m 由表面温度线性过渡到 Tsoil（下边界零通量，Tsoil 只作初值）；
    // 其他（方法 1 历史、钢板）：前 TLASTNUM 个槽按原式 k/(TLASTNUM−1) 过渡，其余槽取深层值（不使用）。
    const float initialTemperatureC = initialTemperature - 273.15f;
    const size_t tlastElementCount = static_cast<size_t>(n_voxel) * static_cast<size_t>(TLAST_STRIDE);
    if (n_voxel < 0
        || tlastElementCount / static_cast<size_t>(TLAST_STRIDE) != static_cast<size_t>(n_voxel)) {
        throw std::overflow_error("Voxeleb: tLast element count overflow");
    }
    // Keep the fixed soil/ship layout. Only walls with >16 cells use the appended
    // pool. The last inline slot of a wall stores its tail index as two exact halves.
    constexpr int inlineCells = TLAST_STRIDE - 1;
    // 仅对启用分层墙体的体元返回热参数，其余返回空指针。
    const auto voxelWall = [&](int i) -> const SoilSet* {
        const int instance = voxelio->voxellinks[i].instanceId;
        if (instance < 0 || size_t(instance) >= instanceio->instanceLinks.size()) return nullptr;
        const int mesh = instanceio->instanceLinks[instance].meshId;
        if (mesh < 0 || size_t(mesh) >= meshio->meshLinks.size()) return nullptr;
        const auto& link = meshio->meshLinks[mesh];
        if (link.type != static_cast<int>(Type::BUILDING) || size_t(link.bioId) >= meshio->soilsets.size()) return nullptr;
        const auto& solid = meshio->soilsets[link.bioId];
        return solid.wallCells > 0 ? &solid : nullptr;
    };
    const bool hasWalls = std::any_of(meshio->soilsets.begin(), meshio->soilsets.end(),
                                     [](const SoilSet& s) { return s.wallCells > 0; });
    size_t wallCount = 0, tail = tlastElementCount;
    voxellstio->wallHistoryTail = 0;
    if (hasWalls) {
        for (int i = 0; i < n_voxel; ++i) if (const auto* wall = voxelWall(i)) {
            ++wallCount;
            voxellstio->wallHistoryTail += std::max(0, wall->wallCells - inlineCells);
        }
        const size_t total = tlastElementCount + voxellstio->wallHistoryTail;
        if (total > std::numeric_limits<uint32_t>::max()) throw std::overflow_error("VoxelEB: wall history index overflow");
        voxellimits::requireStorageRange(voxellstio->m_physicalDevice, "VoxelEB", "temperature and wall history", total, sizeof(TLAST));
        std::cout << "VOXEL_BUILDING_WALL voxels=" << wallCount << " tailCells=" << voxellstio->wallHistoryTail << std::endl;
    }
    std::vector<TLAST> tlast(
        tlastElementCount + voxellstio->wallHistoryTail,
        TLAST{initialTemperatureC, initialTemperatureC});
    const std::vector<double> columnLayers = stream::unified::soilColumnLayers();
    const auto& initialProfileC = voxellstio->initialSoilProfileC;
    size_t profiledColumns = 0;
    for (int i = 0; i < n_voxel; ++i) {
        if (const auto* wall = hasWalls ? voxelWall(i) : nullptr) {
            const size_t start = size_t(i) * TLAST_STRIDE;
            tlast[start + inlineCells] = {float(tail & 65535U), float(tail >> 16)};
            // Steady profile from the first outdoor air temperature to the room,
            // including the final half-cell + 1/h. Both conditional states start equal.
            double resistance = 1.0 / wall->wallIndoorG;
            for (int k = 0; k < wall->wallCells; ++k) resistance += 1.0 / wall->wallConductance[k];
            double r = 0;
            for (int k = 0; k < wall->wallCells; ++k) {
                r += 1.0 / wall->wallConductance[k];
                const float t = float(initialTemperatureC + (wall->wallIndoorC - initialTemperatureC) * r / resistance);
                tlast[k < inlineCells ? start + k : tail++] = {t, t};
            }
            continue;
        }
        const float surfaceTemperatureC = hasInitialSoilTemperature && isSoilVoxel(i)
            ? voxellstio->initialSoilTemperature - 273.15f : initialTemperatureC;
        float deepSoilTemperature = surfaceTemperatureC;
        bool soilColumn = false;
        const int instanceId = voxelio->voxellinks[i].instanceId;
        if (instanceId >= 0
            && instanceId < static_cast<int>(instanceio->instanceLinks.size())) {
            const int meshId = instanceio->instanceLinks[instanceId].meshId;
            if (meshId >= 0
                && meshId < static_cast<int>(meshio->meshLinks.size())) {
                const MeshLink& meshLink = meshio->meshLinks[meshId];
                const int bioId = meshLink.bioId;
                if (meshLink.type == static_cast<int>(Type::SOIL)
                    && bioId >= 0
                    && bioId < static_cast<int>(meshio->soilsets.size())
                    && meshio->soilsets[bioId].method == 2) {
                    soilColumn = true;
                    if (std::isfinite(meshio->soilsets[bioId].Tsoil)
                        && meshio->soilsets[bioId].Tsoil > -100.0f
                        && meshio->soilsets[bioId].Tsoil < 100.0f)
                        deepSoilTemperature = meshio->soilsets[bioId].Tsoil;
                }
            }
        }
        if (soilColumn && initialProfileC) {
            const size_t start = static_cast<size_t>(i) * TLAST_STRIDE;
            for (size_t k = 0; k < initialProfileC->size(); ++k) {
                const float t = (*initialProfileC)[k];
                tlast[start + k] = TLAST{t, t};
            }
            ++profiledColumns;
            continue;
        }
        double top = 0.0;
        for (int k = 0; k < TLAST_STRIDE; ++k) {
            float depthFraction = 1.0f;
            if (soilColumn) {
                const double thickness = k < static_cast<int>(columnLayers.size()) ? columnLayers[static_cast<size_t>(k)] : 0.0;
                depthFraction = static_cast<float>(std::clamp((top + 0.5 * thickness) / stream::unified::kColumnDepth, 0.0, 1.0));
                top += thickness;
            } else if (k < TLASTNUM) {
                depthFraction = TLASTNUM > 1 ? static_cast<float>(k) / static_cast<float>(TLASTNUM - 1) : 0.0f;
            }
            const float profileTemperature = surfaceTemperatureC
                + depthFraction * (deepSoilTemperature - surfaceTemperatureC);
            tlast[static_cast<size_t>(i) * TLAST_STRIDE + k] =
                TLAST{profileTemperature, profileTemperature};
        }
    }
    if (initialProfileC)
        std::cout << "VOXEL_SOIL_PROFILE source=configured depthVoxels=" << profiledColumns
                  << (profiledColumns ? " applied" : " ignored (no depth soil voxels)") << std::endl;
    voxelio->m_pTLASTBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufEvapo, tlast,
                                                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:967"));
    cmdGen.submitAndWait(cmdBufEvapo);

    // Soil method-1 history beyond the TLASTNUM nodes (soilMemoryMode in
    // functions.glsl): SOIL_MEMORY_MODES (sunlit, shaded) pairs per voxel, all
    // zero (the uniform start history has no temperature changes).  Only
    // allocated when a method-1 soil set enables it (control.soilInertiaHistory).
    {
        bool soilMemoryUsed = false;
        for (const SoilSet& soil : meshio->soilsets)
            soilMemoryUsed = soilMemoryUsed || (soil.method == 1 && soil.inertiaHistory == 1);
        const size_t memoryElements = soilMemoryUsed
            ? static_cast<size_t>(n_voxel) * static_cast<size_t>(SOIL_MEMORY_MODES) : 1U;
        if (soilMemoryUsed)
            voxellimits::requireStorageRange(voxellstio->m_physicalDevice, "VoxelEB", "soil inertia history",
                                             static_cast<uint64_t>(n_voxel),
                                             static_cast<uint64_t>(SOIL_MEMORY_MODES) * sizeof(glm::vec2));
        std::vector<glm::vec2> soilMemory(memoryElements, glm::vec2(0.0f));
        auto cmdBufSoilMemory = cmdGen.createCommandBuffer();
        voxelio->m_pSoilMemoryBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(
            cmdBufSoilMemory, soilMemory,
            // 2026-12-16：加 TRANSFER_SRC / DST（control.voxelSensitivity 节点末快照与恢复温度历史）。
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:988"));
        cmdGen.submitAndWait(cmdBufSoilMemory);
        if (soilMemoryUsed)
            std::cout << "SOIL_INERTIA_HISTORY modes=" << SOIL_MEMORY_MODES << " explicitNodes=" << TLASTNUM
                      << " bytes=" << memoryElements * sizeof(glm::vec2) << std::endl;
    }
    // 2026-12-16：逐体元 Vcmax 倍数（control.voxelSensitivity 的 vcmax 组）。未配置时只有一个 1（着色器只在 > 0 且 ≠ 1 时
    //   乘上，结果逐位不变）；配置时每体元一个，初值 1。
    {
        std::vector<float> scales(voxellstio->sensitivityConfigured ? static_cast<size_t>(n_voxel) : 1U, 1.0f);
        if (scales.empty()) scales.assign(1, 1.0f);
        auto cmdBufVcmax = cmdGen.createCommandBuffer();
        voxellstio->m_pVcmaxScaleBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(
            cmdBufVcmax, scales, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:vcmaxScale"));
        cmdGen.submitAndWait(cmdBufVcmax);
    }

    // state
    {
        // Ship waterline contact (minimal VoxelEB ship): switched on only by a
        // Ship material with waterHeatTransferCoefficient > 0.
        bool shipWaterline = false;
        for (const SoilSet& soil : meshio->soilsets)
            shipWaterline = shipWaterline || soil.waterHeatTransferCoefficient > 0.0f;
        voxellstio->shipWaterline = shipWaterline;
        if (shipWaterline) std::cout << "SHIP_WATERLINE\tvoxelEB hull voxels below the waterline exchange with the scene water temperature" << std::endl;
    }
    // EBState 缓冲：能量平衡的定点累加统计量（布局须与 shader/parameters.h 一致，见 structs_cg.h）。
    auto cmdBufState = cmdGen.createCommandBuffer();
    size = sizeof(EBState);
    // voxelio->m_pStateBuffer = std::make_shared<nvvk::Buffer>(m_pAlloc->createBuffer(cmdBufState,
    //                                                          size, &voxelio->m_state,
    //                                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    //                                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    voxelio->m_pStateBuffer = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufState,
                                                             size, &voxelio->m_state,
                                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), "voxeleb/buffer.cpp:1013"));

    cmdGen.submitAndWait(cmdBufState);


    // 步骤 12：虚拟屏幕输出影像缓冲（宽×高×波段个 float，初值 0）与叶面积密度 lad 缓冲。
    ///--------------------------------------------------------------------
    ///  Virtual Sceen properties
    ///--------------------------------------------------------------------
    /// storage
    VkCommandBuffer cmdBufStorage = cmdGen.createCommandBuffer();
    // 检查输出影像的元素数是否超过单个存储缓冲上限（见 shared/histream/outputsize.h），超限抛异常。
    const size_t outputSize = checkedOutputImageElements(voxellstio->m_physicalDevice, voxellstio->imageSize.x, voxellstio->imageSize.y, voxellstio->n_wave);
    std::vector<float> outputImage(outputSize, 0.0);
    virtualio->m_pBufferStorage = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufStorage, outputImage,
                                                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:1030"));
    cmdGen.submitAndWait(cmdBufStorage);


    VkCommandBuffer cmdBufLad = cmdGen.createCommandBuffer();
    surfio->m_pBufferLad = std::make_shared<nvvk::Buffer>(checkedBuffer(m_pAlloc->createBuffer(cmdBufLad, surfio->lads, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), "voxeleb/buffer.cpp:1037"));
    cmdGen.submitAndWait(cmdBufLad);


    // 收尾：释放上传用的暂存缓冲。
    // 注意：函数总是返回 false（疑似遗留写法）；调用方 voxeleb.cpp 未使用返回值。
    m_pAlloc->finalizeAndReleaseStaging();

    return false;

}



// 模块：destroy——销毁 createBuffer 创建的缓冲，辐射场缓冲由其专用分配器销毁并释放分配器。
// 注意：m_pFixedSpectralBuffer、m_pBufferWave、m_pBufferInstanceLink、m_pVoxelLinkBuffer、
//       m_pVoxelNanoBuffer 等在创建时有条件（表为空则不创建），因此销毁前都先判空，
//       未创建的缓冲直接跳过（避免解引用空指针）。
void Buffer::destroy(std::shared_ptr<VoxelebIO> &voxellstio){

    VkDevice & m_device = voxellstio->m_device;
    nvvk::Queue &m_queue  = voxellstio->m_queues[eGCT];
    auto & meshio = voxellstio->m_meshio;
    auto & instanceio = voxellstio->m_instanceio;
    auto & virtualio = voxellstio->m_virtualio;
    auto & m_pAlloc = voxellstio->m_pAlloc;
    auto & voxelio = voxellstio->m_voxelio;
    auto n_voxel = voxellstio->n_voxel;
    auto & m_pAccelStruct = voxellstio->m_pAccelStruct;
    auto & defined = voxellstio->m_defined;
    auto & surfio = voxellstio->m_surfio;


    if (meshio->spectrals.size() > 0)
    {
        m_pAlloc->destroy(*(meshio->m_pBufferSpectral));
    }

    if (meshio->m_pFixedSpectralBuffer) m_pAlloc->destroy(*(meshio->m_pFixedSpectralBuffer));
//    m_pAlloc->destroy(*(voxelio->m_pSurfLBuffer));


    if (meshio->thermals.size() > 0) // no utilise the isTemperature
    {
        m_pAlloc->destroy(*(meshio->m_pBufferThermal));
    }
    m_pAlloc->destroy(*(voxelio->m_pTempeBuffer));

    if (meshio->canopies.size() > 0)
    {
        m_pAlloc->destroy(*(meshio->m_pBufferCanopy));
    }
    m_pAlloc->destroy(*(meshio->m_pBufferMeshLink));

    if (instanceio->m_pBufferInstanceLink) m_pAlloc->destroy(*(instanceio->m_pBufferInstanceLink));
    if (voxelio->m_pVoxelLinkBuffer) m_pAlloc->destroy(*(voxelio->m_pVoxelLinkBuffer));
    if (voxelio->m_pVoxelNanoBuffer) m_pAlloc->destroy(*(voxelio->m_pVoxelNanoBuffer));
    if (voxelio->m_pVoxelHexBuffer) m_pAlloc->destroy(*(voxelio->m_pVoxelHexBuffer));

    m_pAlloc->destroy(*(surfio->m_pBufferLad));

    m_pAlloc->destroy(*(voxellstio->m_pBufferSensor));
    if (voxellstio->m_pBufferWave) m_pAlloc->destroy(*(voxellstio->m_pBufferWave));
   // m_pAlloc->destroy(*(voxellstio->m_pBufferWaveset));
    m_pAlloc->destroy(*(voxellstio->m_pBufferLight));

    for (int i = 0; i < meshio->m_bufferMeshes.size(); i++)
    {
        m_pAlloc->destroy((meshio->m_bufferMeshes[i].vertexBuffer));
        if (meshio->m_bufferMeshes[i].indexBuffer.buffer) m_pAlloc->destroy((meshio->m_bufferMeshes[i].indexBuffer));
    }

    if (voxellstio->atomconds.size() > 0)
    {
        m_pAlloc->destroy(*(voxellstio->m_pBufferAtomcond));
    }

    m_pAlloc->destroy(*(voxelio->m_pDirBuffer));
    if (voxellstio->m_pScatteringStats) m_pAlloc->destroy(*voxellstio->m_pScatteringStats);
    voxellstio->m_radianceAllocator->destroy(*(voxelio->m_pRadsBuffer));
    voxellstio->m_radianceAllocator.reset();
    m_pAlloc->destroy(*(voxelio->m_pNetRadBuffer));
    m_pAlloc->destroy(*(voxelio->m_pPnetBuffer));
    m_pAlloc->destroy(*(virtualio->m_pBufferStorage));

    m_pAlloc->destroy(*(voxellstio->m_pMeteoBuffer));
    m_pAlloc->destroy(*(voxellstio->m_pBufferAero));

    m_pAlloc->destroy(*(voxelio->m_pRaaBuffer));
    m_pAlloc->destroy(*(meshio->m_pLeafBioBuffer));
    m_pAlloc->destroy(*(meshio->m_pSoilSetBuffer));
    m_pAlloc->destroy(*(meshio->m_pWaterSetBuffer));

    m_pAlloc->destroy(*(voxelio->m_pRssBuffer));
    m_pAlloc->destroy(*(voxelio->m_pAirBuffer));

    m_pAlloc->destroy(*(voxelio->m_pFluxBuffer));
    m_pAlloc->destroy(*(voxelio->m_pTLASTBuffer));
    if (voxelio->m_pSoilMemoryBuffer) m_pAlloc->destroy(*(voxelio->m_pSoilMemoryBuffer));
    if (voxellstio->m_pVcmaxScaleBuffer) m_pAlloc->destroy(*(voxellstio->m_pVcmaxScaleBuffer));  // 2026-12-16
    m_pAlloc->destroy(*(voxelio->m_pStateBuffer));

    m_pAlloc->destroy(*voxellstio->m_pFluidVelocityA);
    m_pAlloc->destroy(*voxellstio->m_pFluidVelocityB);
    m_pAlloc->destroy(*voxellstio->m_pFluidScalarA);
    m_pAlloc->destroy(*voxellstio->m_pFluidScalarB);
    m_pAlloc->destroy(*voxellstio->m_pFluidLbmA);
    m_pAlloc->destroy(*voxellstio->m_pFluidLbmB);
    m_pAlloc->destroy(*voxellstio->m_pFluidDensity);
    m_pAlloc->destroy(*voxellstio->m_pFluidMeta);
    m_pAlloc->destroy(*voxellstio->m_pFluidParameters);

    //m_rtBuilder.destroy();
}
