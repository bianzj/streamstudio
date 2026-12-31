// ==========================================================================
// 文件：raytracing_mmwave.cpp
// 功能：RayTracing 模式的三维主动毫米波雷达适配层：Raytracing::outputMmwave。
//   把 RaytracingIO 的三角网格/实例（与光学 CPU 路径、微波、激光雷达同一套几何）转换为 rayscene::Input，
//   逐网格表面类别与土壤水分沿用 Scene::createObjScene 写的 microwaveKindByMesh / microwaveSoilMoistureByMesh，
//   表面温度取热属性受光/阴影均值（mw3d::radarSurfaceTemperatureK），再调用 shared/physics/mmwave_radar.cpp。
// 健壮优先：任何异常只写 warning，不影响光学/热红外/微波/激光雷达产品与退出码。
// ==========================================================================

#include "raytracing.h"

#include "raytracing_host_scene.h"
#include "../shared/io/engine_environment.h"
#include "../shared/physics/mmwave_radar.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

// 从场景网格提取毫米波需要的类别、水分和热属性，按配置执行独立雷达模拟。
void Raytracing::outputMmwave(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio, int progressBase)
{
    if (!modelio || !fileio || !fileio->m_pRaytracingXml) return;
    const auto& cfg = fileio->m_pRaytracingXml->mmwavexml;
    if (!cfg.enabled) return;
    try {
        if (cfg.surface.bands.empty()) throw std::runtime_error("surface band is invalid");
        std::cout << "MMWAVE\t开始毫米波雷达点云模拟（平台 " << histream::mmwave::platformName(cfg.platform) << "，"
                  << cfg.frequencyGHz << " GHz，带宽 " << cfg.bandwidthGHz << " GHz，"
                  << histream::mmwave::polarizationName(cfg.polarization) << "）" << std::endl;
        histream::mmwave::SceneInput scene;
        scene.geometry = histream::raytracing::hostRayScene(*modelio);
        const std::size_t meshes = scene.geometry.meshes.size();
        scene.props.resize(meshes);
        const auto& links = modelio->m_meshio->meshLinks;
        const auto& thermals = modelio->m_meshio->thermals;
        for (std::size_t m = 0; m < meshes; ++m) {
            auto& p = scene.props[m];
            p.kind = m < modelio->microwaveKindByMesh.size() ? modelio->microwaveKindByMesh[m]
                                                              : static_cast<int>(histream::mw3d::SurfaceKind::Other);
            const float smc = m < modelio->microwaveSoilMoistureByMesh.size() ? modelio->microwaveSoilMoistureByMesh[m] : -1.0f;
            // 与 RayTracing 主动微波同一缺省：非 BSM 土壤 0.25 m³ m⁻³。
            p.soilMoisture = std::isfinite(smc) && smc >= 0.0f ? static_cast<double>(smc) : 0.25;
            p.temperatureK = 293.15;
            if (m < links.size() && links[m].thermalId >= 0 && static_cast<std::size_t>(links[m].thermalId) < thermals.size()) {
                const auto& t = thermals[static_cast<std::size_t>(links[m].thermalId)];
                p.temperatureK = histream::mw3d::radarSurfaceTemperatureK(t.sunlitTemperature, t.shadedTemperature);
            }
        }
        int threads = 0;
        if (const char* value = stream_engine::environment("STREAM_ENGINE_CPU_THREADS"); value && *value)
            threads = std::max(0, std::atoi(value));
        // 将独立雷达模拟的完成比例映射到宿主程序使用的进度区间。
        const auto progress = [&](double fraction) {
            const int percent = static_cast<int>(fraction * 100.0);
            if (progressBase >= 0)
                std::cout << "PROGRESS\t" << std::min(99, progressBase + static_cast<int>((99 - progressBase) * fraction))
                          << "\t毫米波雷达点云模拟 " << percent << "%" << std::endl;
            else
                std::cout << "MMWAVE\t点云模拟 " << percent << "%" << std::endl;
        };
        const auto result = histream::mmwave::simulate(cfg, std::move(scene), modelio->projectDir, threads, progress);
        std::cout << "MMWAVE\t完成：" << result.frames << " 帧，每帧射线 " << result.raysPerFrame << "，检测点 "
                  << result.detections << std::endl;
        for (const auto& file : result.files) std::cout << "MMWAVE\t输出 " << file << std::endl;
        for (const auto& warning : result.warnings) std::cerr << "RayTracing: warning: mmWave: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << "RayTracing: warning: mmWave radar simulation failed (" << error.what() << "); continuing\n";
    }
}
