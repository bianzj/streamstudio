// ==========================================================================
// 文件：engine.cpp
// 功能：实现 Engine——按模式创建、初始化、运行和销毁 histream 的各后端，并在 input() 中
//       完成工程 JSON 的前置校验、CPU 线程数设置与数据上传。
// 主要模块：
//   1. executableDirectory：取可执行文件所在目录（Windows 用 GetModuleFileNameW）
//   2. Engine::init：创建后端/IO 对象；非 Facet 模式从工程设置与环境变量选定 GPU 与计算后端
//   3. Engine::input：解析模式 → 校验 → 设置线程环境变量 → FileIO 读 JSON → init → setup/upload
//   4. Engine::create / run / destroy：按模式分派到各后端
//   5. Engine::facetShaderDirectory：定位 FacetRT/FacetEB 着色器目录
// 数据流：命令行(模式, 工程路径, 输出路径) → input → FileIO(*Xml) → 后端 setup/upload → create → run
//       → 退出码。FacetRT/FacetEB 不经 FileIO，只记录路径，由后端自己解析工程。
// 约定：run() 返回 0 成功、1 失败；FacetEB 返回 exitCode（2 = 已完成但有节点未收敛，结果保留，
//       服务端据此把状态置为 non_converged）。
// 环境变量：STREAM_ENGINE_COMPUTE_BACKEND（覆盖计算后端）；input 会设置 STREAM_ENGINE_CPU_THREADS 与
//       LP_NUM_THREADS（指定工程或显式线程数时，两者都取 boundThreadCount 返回的线程预算，并非实测线程数）。
// ==========================================================================

//
// Created by admin on 2024/1/25.
//

#include "../io/engine_environment.h"
#include "../io/projectjson.h"
#include "../physics/engine_protocol_generated.h"  // 2026-12-15：模式名归一化（canonicalSolverMode）
#include "engine.h"
#include "vkcheck.h"
#include "../compute/cpu_executor.h"
#include "../../raytracing/cpu_raytracing.h"
#include "../compute/native_threads.h"
#include "../../voxeleb/cpu_voxeleb.h"
#include "../../voxelrt/cpu_voxelrt.h"
#include "../../voxelrt/host_scene.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include "active_sensors.h"
#endif

namespace {
// 作用：返回当前可执行文件所在目录；非 Windows 或失败时退回当前工作目录。
std::filesystem::path executableDirectory()
{
#ifdef _WIN32
    std::vector<wchar_t> buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(),
                                            static_cast<DWORD>(buffer.size()));
    if (length > 0 && length < buffer.size()) {
        return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
    }
#endif
    return std::filesystem::current_path();
}
}


// 作用：按 mode 创建对应后端对象与 IO 对象。
// 输入：mode；副作用：非 Facet 模式调用 appSetting.init(gpuIndex, 计算后端)。
// 说明：Facet 模式在此直接返回，不初始化 AppSetting；未编译 Facet 后端时请求 Facet 模式抛异常。
void Engine::init(Mode mode)
{
#if STREAM_ENGINE_ENABLE_FACET
    if (mode == Mode::eFacetRT) {
        m_pFacetrt = std::make_shared<Facetrt>();
        m_pFacetrtio = std::make_shared<FacetrtIO>();
        return;
    }
    if (mode == Mode::eFacetEB) {
        m_pFaceteb = std::make_shared<Faceteb>();
        m_pFacetebio = std::make_shared<FacetebIO>();
        return;
    }
#else
    if (mode == Mode::eFacetRT || mode == Mode::eFacetEB)
        throw std::runtime_error("This stream-engine build has no Facet backends (ENGINE_ENABLE_FACET=OFF)");
#endif

    // 步骤 1：确定 GPU 序号与计算后端：默认 0/"auto"（2026-12-05 起，原为 "gpu"），已读入工程时取其 settingxml，
    //         最后允许环境变量 STREAM_ENGINE_COMPUTE_BACKEND 覆盖。
    int gpuIndex = 0;
    std::string backend = "auto";
    if (m_pFileio) {
        const SettingXml* settings = nullptr;
        if (mode == Mode::eRaytracing && m_pFileio->m_pRaytracingXml)
            settings = &m_pFileio->m_pRaytracingXml->settingxml;
        else if (mode == Mode::eVoxelEB && m_pFileio->m_pVoxelebXml)
            settings = &m_pFileio->m_pVoxelebXml->settingxml;
        else if (mode == Mode::eVoxelRT && m_pFileio->m_pVoxelrtXml)
            settings = &m_pFileio->m_pVoxelrtXml->settingxml;
        if (settings) {
            gpuIndex = settings->theGPU;
            backend = settings->computeBackend;
        }
    }
    if (const char* environment = stream_engine::environment("STREAM_ENGINE_COMPUTE_BACKEND"); environment && *environment)
        backend = environment;
    const auto selected = parseComputeBackend(backend);
    if ((mode == Mode::eVoxelRT || mode == Mode::eVoxelEB) && selected != ComputeBackend::Cpu) {
        m_voxelRequest = selected == ComputeBackend::Auto ? "auto" : "gpu";
        appSetting.preferNativeVoxel = !m_inputPath.empty() && m_outputPath.empty();
        if (const char* fail = stream_engine::environment("STREAM_ENGINE_VOXEL_GPU_FAIL"); fail && std::string(fail) == "init")
            throw VulkanExecutionError("injected voxel GPU initialization failure");
    }
    // A8-3：记录 RayTracing 的 auto/gpu 请求，供入口在 GPU 初始化/建资源失败时改用 vk-cpu 重试（并写回退原因）。
    if (mode == Mode::eRaytracing && selected != ComputeBackend::Cpu)
        m_raytracingRequest = selected == ComputeBackend::Auto ? "auto" : "gpu";
    appSetting.init(gpuIndex, selected);

    if(mode == Mode::eRaytracing) {
        m_pRaytracing = std::make_shared<Raytracing>();
        m_pRaytracingio = std::make_shared<RaytracingIO>();
    }else if(mode == Mode::eVoxelEB) {
        m_pVoxeleb = std::make_shared<Voxeleb>();
        m_pVoxelebio = std::make_shared<VoxelebIO>();
    }else if(mode == Mode::eVoxelRT) {
        m_pVoxelrt = std::make_shared<Voxelrt>();
        m_pVoxelrtio = std::make_shared<VoxelrtIO>();
    }
}


// 作用：解析模式并加载工程，准备好各后端的数据。
// 输入：path（工程 JSON）、V（模式字符串 eRaytracing/eVoxelEB/eVoxelRT/eFacetRT/eFacetEB）、
//       outputPath（输出目录，Facet 模式使用）。未知模式抛 std::runtime_error。
void Engine::input(std::string path, std::string V, std::string outputPath, int threadOverride,
                   std::optional<stream_engine::Backend> backendOverride){

    // 步骤 1：模式字符串 → Mode 枚举。
    // 2026-12-15：模式名由协议 canonicalSolverMode 归一化（legacy eVoxelEB、voxeleb、voxel-eb 等均可，大小写不敏感），
    // 只保留 id → Mode 的对应，不再手写 legacy 名表。
    const std::string_view projectMode = stream_engine::protocol::canonicalSolverMode(V);
    if (projectMode == "raytracing") {
        m_mode = Mode::eRaytracing;
    } else if (projectMode == "voxeleb") {
        m_mode = Mode::eVoxelEB;
    } else if (projectMode == "voxelrt") {
        m_mode = Mode::eVoxelRT;
    } else if (projectMode == "facetrt") {
        m_mode = Mode::eFacetRT;
    } else if (projectMode == "faceteb") {
        m_mode = Mode::eFacetEB;
    } else {
        throw std::runtime_error("Unknown mode: " + V);
    }

    // 步骤 2：读取工程并做模式兼容性检查——地形环境（空气/土壤/CO2 谷地超额）仅支持 VoxelEB，
    //         网格镜面反射仅支持 RayTracing；随后设置 CPU 线程数。
    m_inputPath = std::move(path);
    m_outputPath = std::move(outputPath);
    const bool facet = m_mode == Mode::eFacetRT || m_mode == Mode::eFacetEB;
    const auto extension = std::filesystem::path(m_inputPath).extension();
    const bool standaloneObj = facet && (extension == ".obj" || extension == ".OBJ");
    m_nativeCpu = !facet && backendOverride == stream_engine::Backend::Cpu;
    constexpr int kDefaultCpuThreads = 32;
    int projectThreads = kDefaultCpuThreads;
    bool experimentalOpaqueObjects = false;
    std::optional<ProjectJson> project;
    if (!m_inputPath.empty() && !standaloneObj) {
        project.emplace(ProjectJson::load(m_inputPath, projectMode));
        const auto& scene = project->scene();
        if (scene.contains("terrainEnvironment")) {
            const auto& env = scene["terrainEnvironment"];
            if (m_mode != Mode::eVoxelEB &&
                (ProjectJson::boolean(env, "airEnabled", false) ||
                 ProjectJson::boolean(env, "soilEnabled", false) ||
                 ProjectJson::number(env, "co2ValleyExcess", 0.0f) != 0.0f))
                throw std::runtime_error("TerrainEnvironment currently requires eVoxelEB");
        }
        if (m_mode != Mode::eRaytracing && project->hasSpecularReflection())
            throw std::runtime_error("Mesh specular reflection requires eRaytracing");
        projectThreads = ProjectJson::integer(project->control(), "cpuThreads", kDefaultCpuThreads);
        if (projectThreads < 1) projectThreads = kDefaultCpuThreads;
        if (!facet && !backendOverride) {
            const char* environment = stream_engine::environment("STREAM_ENGINE_COMPUTE_BACKEND");
            const auto backend = environment && *environment ? std::string(environment)
                : ProjectJson::string(project->control(), "computeBackend");
            m_nativeCpu = backend == "native-cpu";
        }
        if (m_nativeCpu && m_mode == Mode::eVoxelRT)
            experimentalOpaqueObjects = ProjectJson::boolean(project->control(), "voxelCpuExperimentalOpaqueObjects", false);
    }
    if (m_nativeCpu && (m_inputPath.empty() || !m_outputPath.empty()))
        throw std::invalid_argument("Native CPU requires a VoxelRT, VoxelEB or RayTracing project and configuration.outDir");
    if (!m_inputPath.empty() || threadOverride > 0) {
        const int cpuThreads = stream_engine::boundThreadCount(threadOverride > 0 ? threadOverride : projectThreads);
        m_nativeCpuThreads = cpuThreads;
        const std::string value = std::to_string(cpuThreads);
#ifdef _WIN32
        _putenv_s("STREAM_ENGINE_CPU_THREADS", value.c_str());
        _putenv_s("LP_NUM_THREADS", value.c_str());
#else
        // 非 Windows：POSIX setenv（overwrite=1，与 _putenv_s 的覆盖语义一致）。
        setenv("STREAM_ENGINE_CPU_THREADS", value.c_str(), 1);
        setenv("LP_NUM_THREADS", value.c_str(), 1);
#endif
        if (threadOverride > 0 || m_nativeCpu) {
            histream::cpu::applyThreadCount(cpuThreads);
            std::cout << "stream-engine CPU thread budget: " << cpuThreads << std::endl;
        }
    }
    // 步骤 3：Facet 模式只创建后端并记录输入/输出路径与着色器目录，由后端自行读取工程。
    if (facet) {
        init(m_mode);
#if STREAM_ENGINE_ENABLE_FACET
        if (m_mode == Mode::eFacetRT) {
            m_pFacetrtio->inputPath = m_inputPath;
            m_pFacetrtio->shaderDirectory = facetShaderDirectory("facetrt");
            m_pFacetrtio->outputPath = m_outputPath;
        } else {
            m_pFacetebio->inputPath = m_inputPath;
            m_pFacetebio->shaderDirectory = facetShaderDirectory("faceteb");
            m_pFacetebio->outputPath = m_outputPath;
        }
#endif
        return;
    }

    // 步骤 4：其余模式由 FileIO 解析工程，再 init，然后 setup（Vulkan/设备）与 upload（场景数据上传），
    //         最后记录 definedDir/projectDir（预定义数据目录与工程目录）。
    m_pFileio = std::make_shared<FileIO>();
    if (project) m_pFileio->readJson(*project, m_mode);
    else m_pFileio->readXml({}, m_mode);
    if (m_nativeCpu) {
        // Native CPU implements traditional transport only. Resolve this
        // execution preference on the in-memory copy, before capability checks.
        auto& settings = m_mode == Mode::eRaytracing ? m_pFileio->m_pRaytracingXml->settingxml :
            m_mode == Mode::eVoxelRT ? m_pFileio->m_pVoxelrtXml->settingxml : m_pFileio->m_pVoxelebXml->settingxml;
        if (settings.acceleratedRadiationSolver) {
            settings.acceleratedRadiationSolver = false;
            const char* reason = "native CPU: radiationSolver accelerated -> traditional";
            if (!appSetting.retryReason.empty()) appSetting.retryReason += "; ";
            appSetting.retryReason += reason;
            std::cerr << "stream-engine: warning: " << reason << '\n';
        }
        if (m_mode == Mode::eRaytracing) {
            m_pRaytracing = std::make_shared<Raytracing>();
            m_pRaytracingio = std::make_shared<RaytracingIO>();
            histream::raytracing::prepareCpuScene(m_pFileio, m_pRaytracingio, *m_pRaytracing);
            return;
        }
        m_nativeCpuGeometry = std::make_unique<Geometry>();
        if (m_mode == Mode::eVoxelRT) {
            histream::voxelrt::validateCpuInput(*m_pFileio, experimentalOpaqueObjects);
            m_pVoxelrtio = std::make_shared<VoxelrtIO>();
            histream::voxelrt::prepareHostScene(m_pFileio, m_pVoxelrtio, *m_nativeCpuGeometry);
            histream::voxelrt::validateCpuMaterials(*m_pVoxelrtio);
        } else {
            m_pVoxelebio = std::make_shared<VoxelebIO>();
            histream::voxeleb::prepareCpuSoilScene(m_pFileio, m_pVoxelebio, *m_nativeCpuGeometry);
        }
        return;
    }
    init(m_mode);

    if(m_mode == Mode::eRaytracing) {
        m_pRaytracing->setup(appSetting, m_pRaytracingio);
        // A8-3：upload 是纯 CPU 的场景/工程读入，其失败与设备无关，不触发 vk-cpu 重试。
        m_preparingHost = true;
        m_pRaytracing->upload(m_pFileio, m_pRaytracingio);
        m_preparingHost = false;

        m_pRaytracingio->definedDir = m_pFileio->m_pRaytracingXml->definedDir;
        m_pRaytracingio->projectDir = m_pFileio->m_pRaytracingXml->projectDir;
    }else if(m_mode == Mode::eVoxelEB){

        m_pVoxeleb->setup(appSetting, m_pVoxelebio);
        m_preparingHost = true;
        m_pVoxeleb->upload(m_pFileio, m_pVoxelebio);
        m_preparingHost = false;

        m_pVoxelebio->definedDir = m_pFileio->m_pVoxelebXml->definedDir;
        m_pVoxelebio->projectDir = m_pFileio->m_pVoxelebXml->projectDir;
    }else if(m_mode == Mode::eVoxelRT){
        m_pVoxelrt->setup(appSetting, m_pVoxelrtio);
        m_preparingHost = true;
        histream::voxelrt::prepareHostScene(m_pFileio, m_pVoxelrtio, *m_pVoxelrt->m_pGeometry);
        m_preparingHost = false;
    }
    
}

// 作用：创建所选后端的运行资源；未调用 input 时抛异常；失败返回 false。
//       Facet 后端此处才执行 setup/upload/create 全流程。
bool Engine::create() {
    if (m_nativeCpu) {
        if (!m_pFileio) return false;
        if (m_mode == Mode::eRaytracing) return m_pRaytracing && m_pRaytracingio;
        return m_nativeCpuGeometry && (m_mode == Mode::eVoxelRT ? !!m_pVoxelrtio : !!m_pVoxelebio);
    }

    if (!(
#if STREAM_ENGINE_ENABLE_FACET
          (m_mode == Mode::eFacetRT && m_pFacetrt && m_pFacetrtio) ||
          (m_mode == Mode::eFacetEB && m_pFaceteb && m_pFacetebio) ||
#endif
          (m_mode == Mode::eRaytracing && m_pRaytracing && m_pRaytracingio) ||
          (m_mode == Mode::eVoxelEB && m_pVoxeleb && m_pVoxelebio) ||
          (m_mode == Mode::eVoxelRT && m_pVoxelrt && m_pVoxelrtio))) {
        throw std::runtime_error("Engine::create: engine not initialized, call input() first");
    }

#if STREAM_ENGINE_ENABLE_FACET
    if (m_mode == Mode::eFacetRT) {
        if (!m_pFacetrt || !m_pFacetrt->setup(m_pFacetrtio)) return false;
        if (!m_pFacetrt->upload(m_pFacetrtio)) return false;
        return m_pFacetrt->create(m_pFacetrtio);
    }
    if (m_mode == Mode::eFacetEB) {
        if (!m_pFaceteb || !m_pFaceteb->setup(m_pFacetebio)) return false;
        if (!m_pFaceteb->upload(m_pFacetebio)) return false;
        return m_pFaceteb->create(m_pFacetebio);
    }
#endif
    if (voxelCanRetry()) {
        const char* fail = stream_engine::environment("STREAM_ENGINE_VOXEL_GPU_FAIL");
        if (fail && std::string(fail) == "create") throw VulkanExecutionError("injected voxel GPU resource failure");
    }
    if(m_mode == Mode::eRaytracing) {
        return m_pRaytracing->create(m_pRaytracingio);
    }else if(m_mode == Mode::eVoxelEB){
        return m_pVoxeleb->create(m_pVoxelebio);
    }else if(m_mode == Mode::eVoxelRT){
        return m_pVoxelrt->create(m_pVoxelrtio);
    }
    return false;
}

// 作用：查找 Facet 着色器目录（name 为 "facetrt" 或 "faceteb"）。
// 顺序：可执行文件目录/shader/name → 当前目录/shader/name → 编译期宏目录 → 当前目录路径兜底。
std::string Engine::facetShaderDirectory(const char* name) const
{
    const std::filesystem::path deployed = executableDirectory() / "shader" / name;
    // DEFERRED[中] 安全: path::string() 在 Windows 上按 ANSI 代码页转换，安装目录含代码页外字符时抛 std::system_error（或产生 '?' 路径），着色器加载失败；exists() 对权限错误也会抛异常。理由：需要把着色器目录整体改为 path/wstring 或 u8path（窄字符路径全链路改造），属本轮禁止改动范围。
    if (std::filesystem::exists(deployed)) {
        return deployed.string();
    }
    const std::filesystem::path local = std::filesystem::current_path() / "shader" / name;
    if (std::filesystem::exists(local)) {
        return local.string();
    }
#ifdef HISTREAM_FACETRT_SHADER_DIR
    if (std::string(name) == "facetrt") {
        return HISTREAM_FACETRT_SHADER_DIR;
    }
#endif
#ifdef HISTREAM_FACETEB_SHADER_DIR
    if (std::string(name) == "faceteb") {
        return HISTREAM_FACETEB_SHADER_DIR;
    }
#endif
    return local.string();
}

// 作用：执行所选后端，返回进程退出码（0 成功，1 失败；FacetEB 返回其 exitCode，含 2 = 未收敛）。
int Engine::run() {
    if (m_nativeCpu) {
        if (!create()) throw std::runtime_error("Engine::run: native CPU scene is not initialized");
        const char* solver = m_mode == Mode::eRaytracing ? "raytracing" :
            m_mode == Mode::eVoxelEB ? "voxeleb" : "voxelrt";
        ProjectJson::Json stages{{"geometry", "cpu"}, {"radiation", "cpu"}, {"observation", "cpu"}};
        if (m_mode == Mode::eRaytracing) stages["intersection"] = "cpu";
        if (m_mode == Mode::eVoxelEB) {
            stages["energyBalance"] = "cpu";
            if (!m_pFileio->m_pVoxelebXml->scenexml.primEntities.empty()) {
                stages["shortwaveScattering"] = "cpu";
                stages["leafBiochemistry"] = "cpu";
            }
            if (m_pFileio->m_pVoxelebXml->fluidxml.enabled) stages["fluid"] = "cpu";
        }
        const ProjectJson::Json execution{{"schemaVersion", 1}, {"solver", solver}, {"backend", "cpu"},
            {"threads", m_nativeCpuThreads}, {"stages", stages}, {"radiationSolver", "traditional"},
            {"fallback", appSetting.retryReason}};
        if (m_mode == Mode::eVoxelRT || m_mode == Mode::eVoxelEB) {
            const ProjectJson::Json report{{"requested", appSetting.retryRequested.empty() ? "cpu" : appSetting.retryRequested},
                {"kind", "cpu"}, {"implementation", "native-cpu"}, {"device", "C++ OpenMP"},
                {"threads", m_nativeCpuThreads}, {"fallback", appSetting.retryReason}};
            std::cout << "STREAM_ENGINE_BACKEND\t" << report.dump(-1, ' ', false, ProjectJson::Json::error_handler_t::replace) << std::endl;
        }
        std::cout << "NATIVE_STAGE_BACKENDS\t" << execution.dump() << std::endl;
        if (m_mode == Mode::eRaytracing)
            return histream::raytracing::runCpuScene(m_pFileio, m_pRaytracingio, *m_pRaytracing, m_nativeCpuThreads);
        // 配置级激光雷达 / 毫米波雷达：体元模式全部节点之后运行一次。
        // 2026-12-15：原生 CPU VoxelEB 也把最后节点的逐体元温度（能量平衡结果）交给主动传感器，与 GPU 分支口径一致；
        //   启用逐体元水柱（configuration.scene.soilWater）时同样交出最后节点求解时刻的逐体元表层含水量（与 GPU
        //   voxelAirs.soilMoisture 同义）；未启用时为空，毫米波土壤水分取材质/BSM 值（两后端相同，不再写 warning）。
        //   主求解失败（返回 1）时跳过主动传感器并写 warning。
        if (m_mode == Mode::eVoxelEB) {
            const bool active = m_pFileio->m_pVoxelebXml->lidarxml.enabled || m_pFileio->m_pVoxelebXml->mmwavexml.enabled;
            std::vector<histream::mw3d::VoxelTempState> temps;
            std::vector<float> soilMoisture;
            const int code = histream::voxeleb::runCpuSoilScene(m_pFileio, m_pVoxelebio, *m_nativeCpuGeometry, m_nativeCpuThreads,
                                                                active ? &temps : nullptr, active ? &soilMoisture : nullptr);
            if (active && code == 1)
                std::cerr << "voxeleb: warning: VoxelEB solve failed; LiDAR/mmWave were not simulated\n";
            else if (active) {
                histream::active::runVoxelActiveSensorsForEngine(*m_pFileio, nullptr, m_pVoxelebio.get(),
                    temps.empty() ? nullptr : &temps, soilMoisture.empty() ? nullptr : &soilMoisture, m_nativeCpuThreads);
            }
            return code;
        }
        histream::voxelrt::runCpuScene(m_pFileio, m_pVoxelrtio, *m_nativeCpuGeometry, m_nativeCpuThreads);
        histream::active::runVoxelActiveSensorsForEngine(*m_pFileio, m_pVoxelrtio.get(), nullptr, nullptr, /* 2026-12-15：三维栅格参数的逐体元土壤含水量 */ m_pVoxelrtio->voxelSoilMoisture.empty() ? nullptr : &m_pVoxelrtio->voxelSoilMoisture, m_nativeCpuThreads);
        return 0;
    }
    if (!(
#if STREAM_ENGINE_ENABLE_FACET
          (m_mode == Mode::eFacetRT && m_pFacetrt && m_pFacetrtio) ||
          (m_mode == Mode::eFacetEB && m_pFaceteb && m_pFacetebio) ||
#endif
          (m_mode == Mode::eRaytracing && m_pRaytracing && m_pRaytracingio && m_pFileio) ||
          (m_mode == Mode::eVoxelEB && m_pVoxeleb && m_pVoxelebio && m_pFileio) ||
          (m_mode == Mode::eVoxelRT && m_pVoxelrt && m_pVoxelrtio && m_pFileio))) {
        throw std::runtime_error("Engine::run: engine not initialized, call input() first");
    }

#if STREAM_ENGINE_ENABLE_FACET
    if (m_mode == Mode::eFacetRT) {
        return m_pFacetrt && m_pFacetrt->run(m_pFacetrtio) ? 0 : 1;
    }
    if (m_mode == Mode::eFacetEB) {
        if (!m_pFaceteb || !m_pFacetebio) return 1;
        m_pFaceteb->run(m_pFacetebio);
        // 0 = converged, 2 = finished with non-converged nodes (results kept;
        // the server maps only this FacetEB code to status non_converged), 1 = failed.
        return m_pFacetebio->exitCode;
    }
#endif
    if (m_mode == Mode::eRaytracing) {
        return m_pRaytracing && m_pRaytracing->run(m_pRaytracingio, m_pFileio) ? 0 : 1;
    }
    if (m_mode == Mode::eVoxelEB) {
        if (!m_pVoxeleb) return 1;
        const int code = m_pVoxeleb->run(m_pVoxelebio, m_pFileio);
        // 配置级激光雷达 / 毫米波雷达：全部节点之后运行一次，毫米波用能量平衡后的体元温度与土壤水分。
        // 2026-12-15：主求解失败（返回 1）时跳过主动传感器并写 warning（原先仍用失败状态运行）。
        const bool activeSensors = m_pFileio->m_pVoxelebXml->lidarxml.enabled || m_pFileio->m_pVoxelebXml->mmwavexml.enabled;
        if (activeSensors && code == 1)
            std::cerr << "voxeleb: warning: VoxelEB solve failed; LiDAR/mmWave were not simulated\n";
        else if (activeSensors) {
            std::vector<histream::mw3d::VoxelTempState> temps;
            std::vector<float> soilMoisture;
            try { m_pVoxeleb->downloadVoxelState(m_pVoxelebio, temps, soilMoisture); }
            catch (const std::exception& error) {
                std::cerr << "voxeleb: warning: voxel temperatures could not be read back for LiDAR/mmWave (" << error.what() << ")\n";
                temps.clear();
                soilMoisture.clear();
            }
            histream::active::runVoxelActiveSensorsForEngine(*m_pFileio, nullptr, m_pVoxelebio.get(),
                temps.empty() ? nullptr : &temps, soilMoisture.empty() ? nullptr : &soilMoisture, 0);
        }
        return code;
    }
    if (m_mode == Mode::eVoxelRT) {
        const bool ok = m_pVoxelrt && m_pVoxelrt->run(m_pVoxelrtio, m_pFileio);
        // 2026-12-15：主求解失败时跳过主动传感器并写 warning。
        if (m_pVoxelrt && ok)
            histream::active::runVoxelActiveSensorsForEngine(*m_pFileio, m_pVoxelrtio.get(), nullptr, nullptr, /* 2026-12-15：三维栅格参数的逐体元土壤含水量 */ m_pVoxelrtio->voxelSoilMoisture.empty() ? nullptr : &m_pVoxelrtio->voxelSoilMoisture, 0);
        else if (m_pFileio->m_pVoxelrtXml && (m_pFileio->m_pVoxelrtXml->lidarxml.enabled || m_pFileio->m_pVoxelrtXml->mmwavexml.enabled))
            std::cerr << "voxelrt: warning: VoxelRT solve failed; LiDAR/mmWave were not simulated\n";
        return ok ? 0 : 1;
    }
    return 1;
}

// 作用：销毁所选后端并释放 AppSetting。
// 注意：Facet 模式提前返回，不调用 appSetting.destroy()（因为 init 时未初始化它）。
void Engine::destroy() {
    if (m_nativeCpu) {
        m_nativeCpuGeometry.reset();
        m_pRaytracing.reset();
        m_pRaytracingio.reset();
        m_pVoxelrtio.reset();
        m_pVoxelebio.reset();
        m_pFileio.reset();
        return;
    }

#if STREAM_ENGINE_ENABLE_FACET
    if (m_mode == Mode::eFacetRT) {
        if (m_pFacetrt) m_pFacetrt->destroy(m_pFacetrtio);
        return;
    }
    if (m_mode == Mode::eFacetEB) {
        if (m_pFaceteb) m_pFaceteb->destroy(m_pFacetebio);
        return;
    }
#endif
    if(m_mode == Mode::eRaytracing) {
        if (m_pRaytracing) m_pRaytracing->destroy(m_pRaytracingio);
    }
    else if(m_mode == Mode::eVoxelEB) {
        if (m_pVoxeleb) m_pVoxeleb->destroy(m_pVoxelebio);
    }
    else if(m_mode == Mode::eVoxelRT) {
        if (m_pVoxelrt) m_pVoxelrt->destroy(m_pVoxelrtio);
    }
    appSetting.destroy();


}
