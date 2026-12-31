// ==========================================================================
// 文件：active_sensors.cpp
// 功能：引擎侧主动传感器装配，见 active_sensors.h。
// ==========================================================================

// projectjson.h（nlohmann）须在 structs.h（N1/N2 宏）之前包含。
#include "../io/projectjson.h"
#include "active_sensors.h"

#include "compo.h"
#include "../io/engine_environment.h"
#include "../io/fileio.h"
#include "../physics/voxel_active.h"
#include "../../voxeleb/voxelebio.h"
#include "../../voxelrt/voxelrtio.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace histream::active {
namespace {
// 把 (0, 50] 内的输入按微米换成纳米，其余值原样传递。
float nanometres(float wavelength) { return wavelength > 0.0f && wavelength <= 50.0f ? wavelength * 1000.0f : wavelength; }
}  // namespace

// 将激光波长与场景光谱对应，生成各材质在该波长的光学参数。
std::vector<std::array<double, 2>> laserSpectra(const std::vector<SpectralXml>& materials,
                                                const std::vector<float>& sensorWaves,
                                                const OptCoeff& coefficients,
                                                double wavelengthNm,
                                                const std::vector<char>& used,
                                                std::vector<std::string>& warnings,
                                                const char* log)
{
    const float laser = static_cast<float>(wavelengthNm);
    float sensorMin = 1e30f, sensorMax = -1e30f;
    for (float w : sensorWaves) {
        const float nm = nanometres(w);
        if (nm <= 2500.0f) { sensorMin = std::min(sensorMin, nm); sensorMax = std::max(sensorMax, nm); }
    }
    Compo compo;
    std::vector<std::array<double, 2>> result;
    result.reserve(materials.size());
    for (std::size_t id = 0; id < materials.size(); ++id) {
        const auto& material = materials[id];
        Spectral value{0.2f, 0.0f};
        if (!used.empty() && (id >= used.size() || !used[id])) { result.push_back({0.2, 0.0}); continue; }  // 场景未用到的材质不解析、不告警
        try {
            const auto resolved = compo.resolveSpectrals(material, {laser}, sensorWaves, coefficients);
            if (!resolved.empty()) value = resolved.front();
        } catch (const std::exception& error) {
            warnings.push_back("材质 " + material.spectralName + " 在激光波长的光谱无法解析（" + error.what() + "），按反射率 0.2、不透射");
        }
        if (material.type == spectralType::CUSTOM && (laser < sensorMin - 1.0f || laser > sensorMax + 1.0f))
            warnings.push_back("材质 " + material.spectralName + " 为面板数值光谱，只给到传感器波段，激光波长处取最近波段的值");
        if (log)
            std::cout << log << "\t材质 " << material.spectralName << " @" << laser << " nm：反射率 " << value.reflectance
                      << "，透射率 " << value.transmittance << std::endl;
        result.push_back({value.reflectance, value.transmittance});
    }
    return result;
}

// 从体元 RT 或 EB 的运行数据组装主动传感器请求并交给共用模拟器。
void runVoxelActiveSensorsForEngine(FileIO& io, VoxelrtIO* rt, VoxelebIO* eb,
                                    const std::vector<mw3d::VoxelTempState>* voxelTemps,
                                    const std::vector<float>* voxelSoilMoisture, int threads)
{
    const bool voxelRt = rt != nullptr;
    const char* tag = voxelRt ? "voxelrt" : "voxeleb";
    try {
        if (!rt && !eb) return;
        const lidar::Config& lidarConfig = voxelRt ? io.m_pVoxelrtXml->lidarxml : io.m_pVoxelebXml->lidarxml;
        const mmwave::Config& mmwaveConfig = voxelRt ? io.m_pVoxelrtXml->mmwavexml : io.m_pVoxelebXml->mmwavexml;
        if (!lidarConfig.enabled && !mmwaveConfig.enabled) return;
        const auto& meshio = voxelRt ? rt->m_meshio : eb->m_meshio;
        const auto& instanceio = voxelRt ? rt->m_instanceio : eb->m_instanceio;
        const auto& voxelio = voxelRt ? rt->m_voxelio : eb->m_voxelio;
        const auto& defined = voxelRt ? rt->m_defined : eb->m_defined;
        if (!meshio || !instanceio || !voxelio) throw std::runtime_error("voxel scene is not available");
        const auto& materials = voxelRt ? io.m_pVoxelrtXml->spectralxmls : io.m_pVoxelebXml->spectralxmls;
        const auto& waves = voxelRt ? io.m_pVoxelrtXml->sensorxml.waves : io.m_pVoxelebXml->sensorxml.waves;
        const auto& propxmls = voxelRt ? io.m_pVoxelrtXml->propxmls : io.m_pVoxelebXml->propxmls;
        const auto& background = voxelRt ? io.m_pVoxelrtXml->scenexml.background : io.m_pVoxelebXml->scenexml.background;

        const auto kinds = mw3d::classifyVoxelMeshes(*meshio, propxmls);
        VoxelActiveRequest request;
        auto& view = request.view;
        view.grid = voxelio->nanoHandle.grid<int32_t>();
        view.voxels = &voxelio->voxellinks;
        view.meshes = &meshio->meshLinks;
        view.instances = &instanceio->instanceLinks;
        view.canopies = &meshio->canopies;
        view.soilsets = &meshio->soilsets;
        view.thermals = &meshio->thermals;
        view.voxelTemps = voxelTemps;
        view.voxelSoilMoisture = voxelSoilMoisture;
        view.meshKindOverrides = &kinds;
        view.bsmSmc = meshio->bsm.SMC;
        view.voxelSizeXzy = voxelRt ? rt->voxelSize_XZY : eb->voxelSize_XZY;
        view.voxelLengthM = voxelRt ? rt->stepsize_surface : eb->stepsize_surface;
        request.sizeNorth = background.sceneSize.x;
        request.sizeEast = background.sceneSize.y;
        request.lidar = lidarConfig;
        request.mmwave = mmwaveConfig;
        request.outputDirectory = voxelRt ? rt->projectDir : eb->projectDir;
        request.threads = threads;
        if (request.threads <= 0)
            if (const char* value = stream_engine::environment("STREAM_ENGINE_CPU_THREADS"); value && *value)
                request.threads = std::max(0, std::atoi(value));
        request.tag = tag;
        if (lidarConfig.enabled) {
            std::vector<char> used(materials.size(), 0);
            for (const auto& link : meshio->meshLinks)
                if (link.spectralId >= 0 && static_cast<std::size_t>(link.spectralId) < used.size()) used[static_cast<std::size_t>(link.spectralId)] = 1;
            if (!defined) throw std::runtime_error("spectral model coefficients are not available");
            request.laserOptics = laserSpectra(materials, waves, defined->m_fluspectCoeff, lidarConfig.wavelengthNm, used,
                                               request.lidar.warnings, "LIDAR");
        }
        runVoxelActiveSensors(request);
    } catch (const std::exception& error) {
        std::cerr << tag << ": warning: LiDAR/mmWave were not simulated (" << error.what() << ")\n";
    }
}

}  // namespace histream::active
