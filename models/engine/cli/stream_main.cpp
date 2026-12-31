// ==========================================================================
// 文件：stream_main.cpp
// 功能：处理像元模式与气象强迫子命令；外层入口负责把参数统一成 UTF-8。
// 主要模块/步骤：
//   1. usePackagedProj / readFileList：Windows 下定位 PROJ 数据库，按行读取数据文件清单
//   2. forcingCheck：校验气象强迫元数据（可选再打开数据核对变量、时间、站点）
//   3. dispatch：校验像元 RT/EB 模式，兼容旧 run 命令及气象预设、检查、登记操作
//   4. runPixel：初始化 GDAL，捕获分派过程的标准异常并返回退出码
// 数据流：命令行 → args（UTF-8）→ image.cpp 的 runImage（run）或 forcing/ 下的登记与校验函数
// 退出码：0 成功；1 运行时异常；2 存在未收敛像元（协议 nonConverged）；3 校验失败或登记失败；
//         6 收敛策略中止；64 用法错误；仅旧 run 命令会把未收敛警告 2 映射到 0 并写 stderr。
// 约定：全程路径与字符串为 UTF-8；进度输出由 image.cpp 写 stdout，日志行以 [STREAM] 开头
// ==========================================================================

// stream: STREAM remote-sensing image simulation for Stream Studio.
//   stream run <config.json>
//   stream era5-register <pack.json> [--product auto|era5|era5-land] <file.nc>...
//   stream forcing-preset [name]
//   stream forcing-check <preset|metadata.json> [--data ...] [--json]
#include "engine_commands.h"
#include "../shared/imaging/config.h"
#include "../shared/imaging/image.h"
#include "../shared/physics/energy_convergence.h"
#include "../shared/physics/engine_protocol_generated.h"
#include "../pixeleb/forcing/era5.h"
#include "../pixeleb/forcing/forcing_metadata.h"
#include "../pixeleb/forcing/station_source.h"
#include "../shared/io/raster.h"

#include <cpl_conv.h>
#include <cpl_json.h>
#include <gdal_priv.h>
#include <ogr_srs_api.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <optional>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// 匿名命名空间：仅本文件使用的辅助函数。
namespace {

// 模块：PROJ 数据库定位（仅 Windows）。
// 说明：若可执行文件同目录下有 proj/proj.db，则覆盖 PROJ 的默认搜索路径；否则保持默认。
// PROJ looks for proj.db in its build-time prefix, which does not exist on a customer machine; use the copy
// deployed next to the executable.
void usePackagedProj()
{
#ifdef _WIN32
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (!length || length >= buffer.size()) return;
    buffer.resize(length);
    const std::filesystem::path directory = std::filesystem::path(buffer).parent_path() / "proj";
    if (!std::filesystem::is_regular_file(directory / "proj.db")) return;
    const std::string path = stream::utf8FromPath(directory);
    const char* const paths[] = {path.c_str(), nullptr};
    OSRSetPROJSearchPaths(paths);
#endif
}

// 从 UTF-8 文件读取一行一个的 NetCDF 路径。  Windows 命令行上限约 32767
// 字符，按天/年登记的数据包无法把数百个路径直接放在命令行上。
std::vector<std::string> readFileList(const std::string& listPath)
{
    std::ifstream input(stream::pathFromUtf8(listPath));
    if (!input) throw std::runtime_error("无法打开文件列表：" + listPath);
    std::vector<std::string> files;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) files.push_back(line);
    }
    if (!files.empty() && files.front().size() >= 3
        && static_cast<unsigned char>(files.front()[0]) == 0xEF
        && static_cast<unsigned char>(files.front()[1]) == 0xBB
        && static_cast<unsigned char>(files.front()[2]) == 0xBF) {
        files.front().erase(0, 3);
    }
    if (files.empty()) throw std::runtime_error("文件列表为空：" + listPath);
    return files;
}

// 模块：stream forcing-check 子命令。
// 输入：--data 前首个非选项指定预设、元数据文件或内联 JSON；其后接受站点 CSV 列表或单个网格包索引。
// 输出：返回 0 表示校验通过，3 表示有错误；错误、警告、信息分别输出。
// stream forcing-check <preset|metadata.json|JSON> [--json]: parses and validates a forcing metadata document.
int forcingCheck(const std::vector<std::string>& args)
{
    bool json = false, data = false;
    std::string specifier;
    std::vector<std::string> dataFiles;
    for (size_t index = 1; index < args.size(); ++index) {
        if (args[index] == "--json") json = true;
        else if (args[index] == "--data") data = true;
        else if (data) dataFiles.push_back(args[index]);
        else if (specifier.empty()) specifier = args[index];
    }
    stream::ForcingIssues issues;
    const stream::ForcingMetadata metadata = stream::resolveForcingMetadata(specifier, std::filesystem::current_path(), &issues);
    // 步骤 2：元数据本身无误且给出了 --data 时，再按元数据打开数据
    // （站点 CSV 或网格数据包），把数据侧的警告并入 issues；步骤 1 为上方的元数据解析。
    if (issues.ok() && !dataFiles.empty()) {
        // Second step: open the data with the metadata (variables / columns present, time parsing, coverage).
        try {
            if (metadata.station()) {
                std::vector<std::filesystem::path> files;
                for (const auto& file : dataFiles) files.push_back(stream::pathFromUtf8(file));
                const stream::StationSource source(metadata, files);
                for (const auto& text : source.report().warnings) issues.warning(text);
            } else {
                stream::era5::Pack pack;
                pack.open(stream::pathFromUtf8(dataFiles.front()), &metadata);
                for (const auto& text : pack.report().warnings) issues.warning(text);
            }
        } catch (const std::exception& error) {
            issues.error(error.what());
        }
    }
    // 步骤 3：输出结果。--json 时输出 ok/errors/warnings/notes（元数据无误时附 resolved 摘要）；
    // 否则逐行输出错误、警告、信息及通过提示。退出码 0 = 通过，3 = 有错误。
    if (json) {
        CPLJSONObject root;
        root.Add("ok", issues.ok());
        CPLJSONArray errors, warnings, notes;
        for (const auto& text : issues.errors) errors.Add(text);
        for (const auto& text : issues.warnings) warnings.Add(text);
        for (const auto& text : metadata.notes) notes.Add(text);
        root.Add("errors", errors);
        root.Add("warnings", warnings);
        root.Add("notes", notes);
        if (issues.ok()) {
            CPLJSONDocument summary;
            if (summary.LoadMemory(stream::forcingMetadataSummaryJson(metadata))) root.Add("resolved", summary.GetRoot());
        }
        std::cout << root.Format(CPLJSONObject::PrettyFormat::Pretty) << "\n";
    } else {
        for (const auto& text : issues.errors) std::cout << "错误：" << text << "\n";
        for (const auto& text : issues.warnings) std::cout << "警告：" << text << "\n";
        for (const auto& text : metadata.notes) std::cout << "信息：" << text << "\n";
        if (issues.ok()) std::cout << "气象强迫元数据 \"" << metadata.name << "\"（" << metadata.form << "）校验通过\n";
    }
    return issues.ok() ? 0 : 3;
}

// 作用：打印命令行用法到 stderr，返回协议用法错误码 kExitUsage（64）。
// 2026-12-15：原硬编码 2，与协议 nonConverged = 2 冲突；改用生成的协议常量（与 scene_main.cpp 一致）。
int usage()
{
    std::cerr << "usage: stream-engine <pixelrt|pixeleb> seproject.json [--backend cpu|gpu|auto] [--threads N]\n"
                 "       stream-engine run <config.json> [--threads N] [--backend cpu|gpu|auto]\n"
                 "       stream-engine era5-register <pack.json> [--product auto|era5|era5-land] <file.nc>... [--files-from <list>]\n"
                 "       stream-engine forcing-register <pack.json> --metadata <preset|metadata.json> <file.nc>... [--files-from <list>]\n"
                 "       stream-engine forcing-preset [name]\n"
                 "       stream-engine forcing-check <preset|metadata.json> [--data pack.json|station.csv ...] [--json]\n"
                 "       stream-engine --capabilities\n";
    return stream_engine::protocol::kExitUsage;
}

// 模块：子命令分发。args 不含程序名。
//   run <config>：调用 runImage；forcing-preset：列出预设或输出某预设 JSON；
//   forcing-check：校验元数据；forcing-register：以元数据登记任意网格强迫数据包；
//   era5-register：登记 ERA5/ERA5-Land 数据包（--product 可指定产品）。
// 其他参数组合返回 usage()。
int dispatch(const std::vector<std::string>& args)
{
    const auto canonicalCmd = !args.empty() ? stream_engine::protocol::canonicalSolverMode(args[0]) : std::string_view{};
    const std::string_view modeCmd = canonicalCmd.empty() ? (args.empty() ? std::string_view{} : std::string_view(args[0])) : canonicalCmd;
    if (args.size() >= 2 && (modeCmd == "run" || stream_engine::protocol::isPixelSolver(modeCmd))) {
        using stream_engine::Backend;
        stream_engine::RunOptions options;
        try {
            // "--thermal-vulkan" 是旧脚本的写法（等同 --backend gpu），不再对外宣传。
            options = stream_engine::parseRunOptions(args.begin() + 2, args.end(), "--thermal-vulkan", Backend::Gpu);
            if (options.backend == Backend::VulkanCpu)
                throw std::invalid_argument("--backend vk-cpu is only available for VoxelRT, VoxelEB and RayTracing");
        } catch (const std::invalid_argument& error) {
            std::cerr << "stream: " << error.what() << '\n';
            return stream_engine::protocol::kExitUsage;  // 2026-12-15：原硬编码 2（与 nonConverged 冲突）
        }
        std::optional<stream::TemperatureMode> expectedMode;
        if (modeCmd == "pixelrt") expectedMode = stream::TemperatureMode::Rt;
        if (modeCmd == "pixeleb") expectedMode = stream::TemperatureMode::Eb;
        const int code = stream::runImage(args[1], options, expectedMode);
        // Legacy batch scripts use `run <config>` and treat any non-zero exit as failure.
        // Keep exit 0 for them, but never drop the warning silently: scripts and logs still see it.
        if (modeCmd == "run" && code == stream_engine::kEnergyConvergenceWarningExit) {
            std::cerr << "[STREAM] 警告：存在未收敛像元，结果已保留；"
                         "兼容旧 run 子命令，退出码按 0 返回（新入口 seproject.json 会返回 2）。\n";
            return 0;
        }
        return code;
    }
    if (args.size() >= 1 && args[0] == "forcing-preset") {
        if (args.size() == 1) { for (const auto& name : stream::forcingPresetNames()) std::cout << name << "\n"; return 0; }
        std::cout << stream::forcingPresetJson(args[1]) << "\n";
        return 0;
    }
    if (args.size() >= 2 && args[0] == "forcing-check") return forcingCheck(args);
    if (args.size() >= 4 && args[0] == "forcing-register") {
        std::string spec;
        std::vector<std::string> files;
        for (size_t index = 2; index < args.size(); ++index) {
            if (args[index] == "--metadata" && index + 1 < args.size()) spec = args[++index];
            else if (args[index] == "--files-from" && index + 1 < args.size()) {
                for (const auto& file : readFileList(args[++index])) files.push_back(file);
            }
            else files.push_back(args[index]);
        }
        if (spec.empty()) throw std::runtime_error("forcing-register 需要 --metadata <预设名|元数据.json>");
        // 步骤：判断 spec 是预设名、内联 JSON（以 { 开头）还是文件；文件路径转为绝对路径后再登记。
        // A metadata file is stored by absolute path so the pack still finds it when moved next to the index.
        bool preset = spec.rfind("{", 0) == 0;
        for (const auto& name : stream::forcingPresetNames()) preset = preset || name == spec;
        if (!preset) spec = stream::utf8FromPath(std::filesystem::absolute(stream::pathFromUtf8(spec)));
        const stream::ForcingMetadata metadata = stream::resolveForcingMetadata(spec, std::filesystem::current_path());
        return stream::era5::registerForcingPack(files, stream::pathFromUtf8(args[1]), metadata, spec) ? 0 : 3;
    }
    if (args.size() >= 3 && args[0] == "era5-register") {
        std::string product = "auto";
        std::vector<std::string> files;
        for (size_t index = 2; index < args.size(); ++index) {
            if (args[index] == "--product" && index + 1 < args.size()) product = args[++index];
            else if (args[index] == "--files-from" && index + 1 < args.size()) {
                for (const auto& file : readFileList(args[++index])) files.push_back(file);
            }
            else files.push_back(args[index]);
        }
        return stream::era5::registerPack(files, stream::pathFromUtf8(args[1]), product) ? 0 : 3;
    }
    return usage();
}

}  // namespace

// 按编译开关追加像元 Vulkan 能力声明；这里不枚举设备，也不决定某次求解实际使用的后端。
void stream_engine::writePixelCapabilities(std::ostream& output)
{
    // 报告编译进来的能力而非本次调度结果。保留原热红外区间，光学与能量核分别注明。
#if STREAM_PIXEL_VULKAN
    output << R"json(,"pixelVulkan":true,"pixelVulkanRequirements":{"bandsMicrometres":[3,20],"opticalNanometres":[400,2500],"otherBands":"cpu",)json"
              R"json("scene":"per-pixel imaging with CPU fallback","terrainModes":["none","single","facet","cones"],"vulkan":"1.1",)json"
              R"json("device":["discrete GPU","integrated GPU"],"energyBalance":"gpu+cpu","inversion":false,"assimilation":false,"fallback":"cpu"})json";
#else
    output << R"json(,"pixelVulkan":false)json";
#endif
}

// 配置实时进度输出及 UTF-8 路径，注册 GDAL 后分派子命令；分派异常写入 stderr 并返回 1。
int stream_engine::runPixel(const std::vector<std::string>& args)
{
    // 步骤 1：stdout/stderr 设为无缓冲，使进度行（STREAM\tprogress ...）能被服务端实时读取。
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    if (args.empty()) return usage();
    // Paths are UTF-8 throughout; GDAL must interpret file names the same way.
    CPLSetConfigOption("GDAL_FILENAME_IS_UTF8", "YES");
    // 步骤 2：注册 GDAL 驱动，并（Windows）指向随程序部署的 PROJ 数据库。
    GDALAllRegister();
    usePackagedProj();
    try {
        return dispatch(args);
    } catch (const std::exception& error) {
        std::cerr << "[STREAM] 错误：" << error.what() << '\n';
        return 1;
    }
}
