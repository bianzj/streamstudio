// ==========================================================================
// 文件：raytracing_lidar.cpp
// 功能：RayTracing 模式的三维激光雷达适配层：Raytracing::outputLidar。
//   把 RaytracingIO 的三角网格/实例（与光学 CPU 路径、微波同一套几何）转换为 lidar::SceneInput，
//   按激光波长从各材质光谱重新取反射率/透射率（Compo::resolveSpectrals，与光学波段同一套 PROSPECT/BSM/
//   导入光谱/面板数值规则），表面类别沿用 Scene::createObjScene 写的 microwaveKindByMesh，再调用
//   shared/physics/lidar.cpp 模拟并写出产品。
// 健壮优先：任何异常只写 warning，不影响光学/热红外/微波产品与退出码。
// ==========================================================================

#include "raytracing.h"

#include "../shared/io/engine_environment.h"
#include "raytracing_host_scene.h"
#include "../shared/histream/active_sensors.h"
#include "../shared/physics/lidar.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>


// 为启用的激光雷达准备几何和激光波长处的材料响应，模拟失败只报告警告。
void Raytracing::outputLidar(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio, int progressBase)
{
    if (!modelio || !fileio || !fileio->m_pRaytracingXml) return;
    const auto& xml = *fileio->m_pRaytracingXml;
    const auto& cfg = xml.lidarxml;
    if (!cfg.enabled) return;
    try {
        std::cout << "LIDAR\t开始激光雷达点云模拟（平台 " << histream::lidar::platformName(cfg.platform)
                  << "，波长 " << cfg.wavelengthNm << " nm）" << std::endl;
        histream::lidar::Config config = cfg;
        // 2026-12-15：网格/光谱系数未就绪时写 warning 跳过（原先直接解引用空指针，与 active_sensors.cpp 同一检查）。
        if (!modelio->m_meshio) throw std::runtime_error("mesh scene is not available");
        if (!modelio->m_defined) throw std::runtime_error("spectral model coefficients are not available");
        // 步骤 1：各材质在激光波长的反射率/透射率（按 spectralId 下标，与 MeshLink.spectralId 一致；与体元模式共用 laserSpectra）。
        std::vector<char> used(xml.spectralxmls.size(), 0);
        for (const auto& link : modelio->m_meshio->meshLinks)
            if (link.spectralId >= 0 && static_cast<std::size_t>(link.spectralId) < used.size()) used[static_cast<std::size_t>(link.spectralId)] = 1;
        const auto laserSpectra = histream::active::laserSpectra(xml.spectralxmls, xml.sensorxml.waves, modelio->m_defined->m_fluspectCoeff,
                                                                 cfg.wavelengthNm, used, config.warnings, "LIDAR");
        // 步骤 2：几何与逐网格光学属性。背景网格（meshId 0）为地面。
        histream::lidar::SceneInput scene;
        {
            auto geometry = histream::raytracing::hostRayScene(*modelio);
            scene.sizeNorth = geometry.sizeNorth;
            scene.sizeEast = geometry.sizeEast;
            scene.meshes = std::move(geometry.meshes);
            scene.instances = std::move(geometry.instances);
        }
        scene.optics.reserve(scene.meshes.size());
        for (std::size_t m = 0; m < scene.meshes.size(); ++m) {
            histream::lidar::MeshOptics optics;
            if (m < modelio->m_meshio->meshLinks.size()) {
                const int spectralId = modelio->m_meshio->meshLinks[m].spectralId;
                if (spectralId >= 0 && static_cast<std::size_t>(spectralId) < laserSpectra.size()) {
                    optics.reflectance = laserSpectra[static_cast<std::size_t>(spectralId)][0];
                    optics.transmittance = laserSpectra[static_cast<std::size_t>(spectralId)][1];
                }
            }
            optics.kind = m < modelio->microwaveKindByMesh.size() ? modelio->microwaveKindByMesh[m] : histream::lidar::kOther;
            optics.ground = m == 0;
            // 只有植被叶片按透射率穿透；其余固体视为不透明（材质透射率多为光学薄片的数值约定）。
            if (optics.kind != histream::lidar::kVegetation) optics.transmittance = 0.0;
            scene.optics.push_back(optics);
        }
        int threads = 0;
        if (const char* value = stream_engine::environment("STREAM_ENGINE_CPU_THREADS"); value && *value)
            threads = std::max(0, std::atoi(value));
        int lastPercent = -1;
        // 仅当进度跨过下一个 10% 区间时更新提示，避免逐束输出日志。
        const auto progress = [&](double fraction) {
            const int percent = static_cast<int>(fraction * 100.0);
            if (percent / 10 == lastPercent / 10) return;
            lastPercent = percent;
            if (progressBase >= 0)
                std::cout << "PROGRESS\t" << std::min(99, progressBase + static_cast<int>((99 - progressBase) * fraction))
                          << "\t激光雷达点云模拟 " << percent << "%" << std::endl;
            else
                std::cout << "LIDAR\t点云模拟 " << percent << "%" << std::endl;
        };
        const auto result = histream::lidar::simulate(config, std::move(scene), modelio->projectDir, threads, progress);
        std::cout << "LIDAR\t完成：脉冲 " << result.pulses << "，有回波 " << result.pulsesWithReturn << "，点数 " << result.points << std::endl;
        for (const auto& file : result.files) std::cout << "LIDAR\t输出 " << file << std::endl;
        for (const auto& warning : result.warnings) std::cerr << "RayTracing: warning: LiDAR: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << "RayTracing: warning: LiDAR simulation failed (" << error.what() << "); continuing\n";
    }
}
