// ==========================================================================
// 文件：main.cpp
// 功能：三维模式的命令行入口：解析命令行、分派模式，并按固定顺序驱动 Engine 的生命周期。
// 主要模块/步骤：
//   1. 退出码约定与 printUsage（匿名命名空间）
//   2. main 步骤 1：Windows 下关闭崩溃/中止对话框（本程序是无交互的后台 worker）
//   3. main 步骤 2：模式分派——扩展模式（ExtensionRegistry）、--list-devices、内置模式
//   4. main 步骤 3：校验模式名与工程路径（--builtin-example 仅 Voxel/Raytracing 模式）
//   5. main 步骤 4：Engine.input → create → run → destroy，各阶段异常映射为不同退出码
// 命令行：stream-engine <eVoxelEB|eFacetEB|eFacetRT|eVoxelRT|eRaytracing> <project.json> [output.json]
// 数据流：server.mjs 以子进程启动本程序 → 读取 project.json → 引擎计算 → 写 output.json（输出路径可选）。
// 退出码：0 成功；1 运行失败；2 FacetEB 有未收敛节点（结果保留）；3 资源创建失败；4 初始化失败；
//         5 设备查询失败；64 用法错误（与 server.mjs 的 ENGINE_EXIT 一致）。
// 与其他文件：engine.h（Engine）、base/extension.h（扩展模式注册）、base/appsetting.cpp（--list-devices）。
// ==========================================================================



#pragma once
#include <cstdlib>
#include <iostream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <crtdbg.h>
#endif


#include <vulkan/vulkan.hpp>
#include <cpl_conv.h>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE


#include "../shared/histream/engine.h"
#include "../shared/histream/vkcheck.h"
#include "../shared/histream/extension.h"
#include "engine_commands.h"
#include "../shared/compute/run_options.h"
#include "../shared/physics/engine_protocol_generated.h"
#include <filesystem>
#include <vector>


using namespace std;

namespace {
// Process exit codes are defined once in protocol/engine.json (generated header below):
//   0 success, 1 run failed, 2 finished with non-converged nodes (results kept),
//   3 resource creation failed (or FacetEB CPU/GPU audit mismatch),
//   4 initialization failed, 5 device query failed, 6 energy-balance threshold aborted,
//   64 usage error (EX_USAGE).  The server reads the same values from the generated JS module.
constexpr int kExitUsage = stream_engine::protocol::kExitUsage;

std::string canonicalMode(std::string mode)
{
    const auto legacy = stream_engine::protocol::legacySolverMode(mode);
    if (!legacy.empty()) return std::string(legacy);
    return mode;
}

void applyBackend(stream_engine::Backend backend, bool facetMode)
{
    using stream_engine::Backend;
    if (!facetMode && backend == Backend::Cpu) return;
    const char* name = facetMode ? "STREAM_ENGINE_FACET_BACKEND" : "STREAM_ENGINE_COMPUTE_BACKEND";
    const char* value = "gpu";
    if (backend == Backend::Cpu || backend == Backend::VulkanCpu) value = "cpu";
    if (backend == Backend::Auto) value = "auto";
#ifdef _WIN32
    const int status = _putenv_s(name, value);
#else
    const int status = setenv(name, value, 1);
#endif
    if (status != 0) throw std::runtime_error(std::string("Cannot set ") + name);
}

// 作用：向 stderr 打印用法，并追加各扩展模式自己声明的 usage 行。
void printUsage(const histream::ExtensionRegistry& extensions) {
    std::cerr << "Usage: stream-engine <voxelrt|voxeleb|facetrt|faceteb|raytracing> seproject.json\n"
                 "       [--backend cpu|gpu|auto|vk-cpu] [--threads N]\n"
                 "       stream-engine <eVoxelRT|eVoxelEB|eRaytracing> <project.json> --native-cpu [--threads N]\n"
                 "       stream-engine <eVoxelEB|eVoxelRT|eRaytracing> --builtin-example [--threads N]\n"
                 "       stream-engine --list-devices | --capabilities\n";
    for (const auto& extension : extensions.modes())
        std::cerr << "       " << extension.usage << '\n';
}
}

// 2026-12-15：三维模式列表由协议 kSolvers（domain = scene）推导，不再手写；未编译面元时去掉 facet 族。
const char* stream_engine::sceneModes()
{
    static const std::string modes = [] {
        std::string text;
        for (const auto& solver : stream_engine::protocol::kSolvers) {
            if (solver.domain != "scene") continue;
#if !STREAM_ENGINE_ENABLE_FACET
            if (solver.family == "facet") continue;
#endif
            if (!text.empty()) text += ',';
            text += '"';
            text += solver.id;
            text += '"';
        }
        return text;
    }();
    return modes.c_str();
}

void stream_engine::writeSceneCapabilities(std::ostream& output)
{
    output << R"json(,"nativeCpuSolvers":["voxelrt","voxeleb","raytracing"],)json"
            R"json("raytracingCpu":{"projection":["parallel","perspective"],"material":"opaque Lambertian meshes on a flat background","sampling":["sobol","legacy"],"adaptiveSampling":false,"spectrum":"400-2500 nm and ≥6 μm","output":"GeoTIFF","radiationSolver":"traditional"},)json"
            R"json("voxelrtCpu":{"multipleViews":true,"multipleSamples":true,"projection":"parallel","material":"flat soil (Lambertian or Hapke) and turbid vegetation","canopyTransport":["LIDF","Kuusk","multiple scattering"],"atmosphereLut":true,"experimentalObjectOption":"configuration.control.voxelCpuExperimentalOpaqueObjects","spectrum":"optical, reflected solar MWIR and thermal","output":"GeoTIFF","radiationSolver":"traditional"},)json"
            R"json("voxelebCpu":{"multipleViews":true,"multipleSamples":true,"projection":"parallel","material":"flat soil (Lambertian or Hapke) and turbid vegetation","photosynthesisModel":["collatz","md12"],"canopyProcessOutput":true,"soilTemperatureMethods":[0,1,2],"soilInertiaHistory":["truncated","full"],"atmosphereLut":true,"atmosphericExchange":"neutral or MOST","fluid":{"model":"D3Q19 BGK","domain":"flat bare soil","resolvedAirTemperature":true,"localWindResistance":"optional with fluid.enabled","output":["wind GeoTIFF","air-temperature GeoTIFF"]},"spectrum":"optical from 400 nm, reflected solar MWIR and thermal","output":"GeoTIFF and soil balance diagnostics","radiationSolver":"traditional"})json";
}
// 函数：main。输入：argv[1]=模式，argv[2]=工程 JSON 路径，argv[3]=可选输出路径。
// 返回：见文件头的退出码约定。
int stream_engine::runScene(int argc, char **argv) {

#ifdef _WIN32
    // This executable is a non-interactive worker. Report failures through
    // stderr/exit codes and suppress Windows crash/abort dialog boxes.
    // 步骤 1：作为后台 worker，不弹出系统错误框，失败只通过 stderr 与退出码报告。
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif

    // const InputParser parser(argc, argv);
    // const string path = parser.getString("-w", "");     //// 路径，单独运行时的文件夹
    // const string version = parser.getString("-v", "");  ////
    // std::string filePath;
    // if (version.empty())
    // {
    //     cout << "Wrong version input" << endl;
    //     return true;
    // }
    // if (!path.empty())
    // {
    // }


    // std::string version = "eVoxeleb";
    // std::string path= "D://data//hyperSpectral//test_1202";
    // std::string filePath;

    // 步骤 2：确定运行模式并先处理扩展模式、空参数与设备查询。
    std::string mode = argc > 1 ? argv[1] : "";
    // Out-of-tree extension modes (none in the core build; see src/base/extension.h).
    histream::ExtensionRegistry extensions;
    histream::registerExtensions(extensions);
    if (mode.empty()) {
        // No arguments: print usage instead of silently running a built-in example.
        printUsage(extensions);
        return kExitUsage;
    }
    if (const auto* extension = extensions.find(mode)) {
        try {
            return extension->run(argc, argv, histream::executablePath(argv[0]));
        } catch (const std::exception& error) {
            std::cerr << "stream-engine " << mode << " failed: " << error.what() << '\n';
            return 1;
        }
    }
    // --list-devices：输出一行 STREAM_ENGINE_DEVICES<TAB>JSON，供服务端枚举可用 GPU/CPU 设备。
    if (mode == "--list-devices") {
        try {
            std::cout << "STREAM_ENGINE_DEVICES\t" << AppSetting::describeDevices() << std::endl;
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "stream-engine device query failed: " << error.what() << '\n';
            return stream_engine::protocol::kExitDeviceQuery;  // 2026-12-15：协议常量（原硬编码 5）
        }
    }
    // 路径与代码页（2026-12-01 更新）：统一入口 engine_main.cpp 用 wmain 取宽字符参数，再把参数转成本地代码页后传到这里
    // （localCodePage）；某个字符在当前代码页里没有对应字符时，入口现在会立即给出明确报错，不再静默变成 '?'。
    // 三维引擎内部仍是 ANSI 窄字符路径，所以含此类字符的路径由 Stream Studio 服务端建立纯 ASCII 的目录别名后再交给引擎
    // （server/ascii-path.mjs）；直接用命令行运行时请使用代码页能表示的路径。根治需要把三维引擎内部全部改成宽字符/UTF-8 路径。
    // 步骤 3：内置模式的参数校验——模式名、工程路径与 --builtin-example。
    mode = canonicalMode(std::move(mode));
    std::string inputPath = argc > 2 ? argv[2] : "";
    // 2026-12-15：合法三维模式由协议推导（isSceneSolver 接受 legacy 名 eVoxelEB 等，大小写不敏感），不再手写列表。
    if (!stream_engine::protocol::isSceneSolver(mode)) {
        printUsage(extensions);
        return kExitUsage;
    }
    const auto* solver = stream_engine::protocol::findSolver(mode);
    const bool facetMode = solver && solver->family == "facet";
    std::string outputPath;
    int optionIndex = argc < 3 ? argc : 3;
    if (optionIndex < argc && std::string_view(argv[optionIndex]).rfind("--", 0) != 0)
        outputPath = argv[optionIndex++];
    using stream_engine::Backend;
    stream_engine::RunOptions options;
    try {
        options = stream_engine::parseRunOptions(argv + optionIndex, argv + argc, facetMode ? "" : "--native-cpu", Backend::Cpu);
        if (facetMode && options.backend == Backend::VulkanCpu)
            throw std::invalid_argument("--backend vk-cpu is only available for VoxelRT, VoxelEB and RayTracing");
    } catch (const std::invalid_argument& error) {
        std::cerr << "stream-engine: " << error.what() << '\n';
        return kExitUsage;
    }
    const bool nativeCpu = !facetMode && options.backend == Backend::Cpu;
    if (nativeCpu && (inputPath.empty() || inputPath == "--builtin-example" || !outputPath.empty())) {
        std::cerr << "stream-engine: native CPU requires a project.json and configuration.outDir\n";
        return kExitUsage;
    }
    // An empty project path used to fall through to FileIO's built-in XML
    // example, silently writing into the example directory and exiting 0.
    // Keep that only behind the explicit --builtin-example switch (Voxel/
    // Raytracing modes; Facet modes have no built-in example).
    if (inputPath == "--builtin-example") {
        if (facetMode) {
            std::cerr << "--builtin-example is not available for " << mode << '\n';
            return kExitUsage;
        }
        inputPath.clear();
    } else if (inputPath.empty()) {
        std::cerr << "stream-engine: a seproject.json or project.json path is required for " << mode << '\n';
        printUsage(extensions);
        return kExitUsage;
    }

    // Engine path strings are native code-page strings (std::filesystem::path::string()),
    // so GDAL must interpret file names the same way in every module.
    // 步骤 4：创建并驱动引擎。先设置 GDAL 文件名按本地代码页解释，与引擎内路径字符串一致。
    CPLSetConfigOption("GDAL_FILENAME_IS_UTF8", "NO");

    // 不跨后端搬运半完成的 GPU 温度、LBM 状态或统计。重试从首个请求时次开始，
    // 每次都由独立的 Engine/FileIO 重读输入并重写同名产品。严格 CPU 请求不偷偷运行 Mesa。
    std::string requested, reason;
    auto backend = options.backend;
    for (;;) {
        Engine engine;
        engine.setRetry(requested.empty() && backend == Backend::VulkanCpu ? "vk-cpu" : requested, reason);
        bool created = false, running = false;
        int code = 4;
        std::string failure;
        bool canRetry = false;
        bool raytracingRetry = false;  // A8-3：RayTracing GPU 初始化/建资源失败 → 改用 vk-cpu 重试
        try {
            if (backend) applyBackend(*backend, facetMode);
            engine.input(inputPath, mode, outputPath, options.threads, backend);
            code = 3;
            if (!engine.create()) throw std::runtime_error("resource creation returned false for " + mode);
            created = true;
            running = true;
            code = 1;
            code = engine.run();
        } catch (const VulkanExecutionError& error) {
            failure = error.what();
            canRetry = engine.voxelCanRetry();
            raytracingRetry = !running && engine.raytracingCanRetry();
        } catch (const std::exception& error) {
            failure = error.what();
            // Vulkan 初始化和资源创建还可能抛出普通异常。运行期只接受设备类异常。
            canRetry = !running && engine.voxelCanRetry();
            // A8-3：RayTracing 只在运行前（设备初始化/资源创建）重试，运行期失败不重跑，避免重复写产品。
            raytracingRetry = !running && engine.raytracingCanRetry();
        }
        // 部分创建的 Vulkan 资源不能调用完整 destroy；成功创建的设备先释放再重试。
        if (created) try { engine.destroy(); }
        catch (const std::exception& error) {
            std::cerr << "stream-engine: warning: cleanup failed (" << error.what() << "); results are kept\n";
        }
        if (failure.empty()) return code;
        const char* phase = running ? "run" : code == 3 ? "resource creation" : "initialization";
        if (canRetry && requested.empty() && !inputPath.empty() && outputPath.empty()) {
            requested = engine.voxelRequest();
            reason = std::string("GPU ") + phase + " failed: " + failure + "; restarting on native C++ OpenMP";
            backend = Backend::Cpu;
        } else if (!requested.empty() && backend == Backend::Cpu && !running) {
            // 原生尚未覆盖的体元类型不能删物体或改材质；改用软件 Vulkan 执行原着色器。
            reason += "; native CPU unavailable: " + failure + "; retrying with software Vulkan (vk-cpu)";
            backend = Backend::VulkanCpu;
        } else if (raytracingRetry && requested.empty()) {
            // A8-3：RayTracing 没有体元那样的原生重试链；auto/gpu 请求下 GPU 设备创建或资源创建失败时，
            //       改用只加载 Mesa lavapipe 的软件 Vulkan 执行同一着色器（结果口径不变，仅变慢），
            //       回退原因经 setRetry 写入 STREAM_ENGINE_BACKEND 行的 fallback，并在下方打印 warning。
            //       requested 非空保证只重试一次；lavapipe 不可用时第二次失败按原退出码报告。
            requested = engine.raytracingRequest();
            reason = std::string("GPU ") + phase + " failed: " + failure
                + "; retrying with software Vulkan on the CPU (Mesa lavapipe, vk-cpu)";
            backend = Backend::VulkanCpu;
        } else {
            std::cerr << "stream-engine " << phase << " failed: " << failure << '\n';
            return code;
        }
        std::cerr << "stream-engine: warning: " << reason << std::endl;
    }
}
