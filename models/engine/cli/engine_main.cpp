// 统一命令行入口：解析工程执行模式和协议别名，按编译开关分派到像元、三维或 USD 工具。
#include "engine_commands.h"
#include "../shared/io/seproject.h"
#include "../shared/physics/engine_protocol_generated.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

// 2026-12-15：像元模式列表由协议 kSolvers（domain = pixel）推导，不再手写 "pixelrt","pixeleb"。
void writeSolverIds(std::ostream& output, std::string_view domain)
{
    bool first = true;
    for (const auto& solver : stream_engine::protocol::kSolvers) {
        if (solver.domain != domain) continue;
        if (!first) output << ',';
        output << '"' << solver.id << '"';
        first = false;
    }
}

// 合并已编译模块的能力字段，向标准输出写出一行完整 JSON。
void printCapabilities()
{
    std::cout << R"json({"runOptions":["--backend","--threads"],"threadsOverride":true,"modes":[)json";
#if STREAM_ENGINE_PIXEL
    writeSolverIds(std::cout, "pixel");
#endif
#if STREAM_ENGINE_SCENE
#if STREAM_ENGINE_PIXEL
    std::cout << ',';
#endif
    std::cout << stream_engine::sceneModes();
#endif
    std::cout << ']';
#if STREAM_ENGINE_PIXEL
    stream_engine::writePixelCapabilities(std::cout);
#endif
#if STREAM_ENGINE_SCENE
    stream_engine::writeSceneCapabilities(std::cout);
#endif
    std::cout << R"json(,"usdImport":)json" << (STREAM_ENGINE_USD ? "true" : "false") << "}\n";
}

// 从协议列出全部模式的调用格式；本次构建的实际支持范围由 --capabilities 提供。
void printUsage(std::ostream& output)
{
    // 2026-12-15：模式列表由协议 kSolverIds 推导。
    std::string modes;
    for (const auto id : stream_engine::protocol::kSolverIds) {
        if (!modes.empty()) modes += '|';
        modes += id;
    }
    output << "Usage: stream-engine seproject.json [--backend cpu|gpu|auto|vk-cpu] [--threads N]\n"
              "       stream-engine <" << modes << "> seproject.json [--backend ...] [--threads N]\n"
              "       stream-engine --capabilities | --list-devices\n"
              "       stream-engine usd read <scene.usd|usda|usdc|usdz> <output-directory>\n";
}

#if defined(_WIN32) && STREAM_ENGINE_SCENE
// 三维引擎内部全是本地代码页（ANSI）窄字符路径。strict=true 时，如果某个字符在当前代码页里没有对应字符，
// 不再静默变成 '?'（或“最接近的字符”）——那会让后面所有文件打开失败，而且报错里看不出原因——而是立刻给出明确说明。
// 服务端（Stream Studio）遇到这类路径会自动建立纯 ASCII 的目录别名，不会走到这里；直接用命令行时请移到英文路径。
std::string localCodePage(const std::string& utf8, bool strict)
{
    const auto wide = std::filesystem::u8path(utf8).wstring();
    BOOL usedDefault = FALSE;
    const int length = WideCharToMultiByte(CP_ACP, strict ? WC_NO_BEST_FIT_CHARS : 0, wide.c_str(), -1, nullptr, 0, nullptr,
                                           strict ? &usedDefault : nullptr);
    if (length == 0) throw std::runtime_error("Cannot encode a 3D command argument");
    std::string encoded(length, '\0');
    usedDefault = FALSE;
    if (!WideCharToMultiByte(CP_ACP, strict ? WC_NO_BEST_FIT_CHARS : 0, wide.c_str(), -1, encoded.data(), length, nullptr,
                             strict ? &usedDefault : nullptr))
        throw std::runtime_error("Cannot encode a 3D command argument");
    if (strict && usedDefault)
        throw std::runtime_error("the path contains characters the system code page cannot represent, so the 3D engine "
                                 "cannot open it: " + utf8 + " (move the project to a path the code page can represent, "
                                 "or run it from Stream Studio, which maps such paths to an ASCII alias)");
    encoded.pop_back();
    return encoded;
}
#endif

// 原地补入工程声明的模式并规范化命令名；仅 Windows 三维路径再转换为本地代码页。
int dispatch(std::vector<std::string>& args)
{
    if (args.size() < 2 || args[1] == "--help") {
        printUsage(args.size() < 2 ? std::cerr : std::cout);
        return args.size() < 2 ? stream_engine::protocol::kExitUsage : 0;  // 2026-12-15：用协议常量（原硬编码 64）
    }
    const auto input = std::filesystem::u8path(args[1]);
    if (stream_engine::isSeProject(input)) {
        args.insert(args.begin() + 1, stream_engine::readSeProjectExecutionMode(input));
    }
    if (const auto canonical = stream_engine::protocol::canonicalSolverMode(args[1]); !canonical.empty()) {
        args[1] = std::string(canonical);
    }
    const std::string_view command = args[1];
    if (args.size() == 2 && command == "--capabilities") {
        printCapabilities();
        return 0;
    }
    if (command == "usd") {
#if STREAM_ENGINE_USD
        return stream_engine::runUsd({args.begin() + 2, args.end()}, stream_engine::runtimeDirectory(args.front()));
#else
        std::cerr << "This stream-engine build does not include OpenUSD support\n";
        return stream_engine::protocol::kExitUsage;  // 2026-12-15：原硬编码 2，与协议 nonConverged = 2 冲突
#endif
    }
    if (stream_engine::protocol::isPixelSolver(command) || command == "run" ||
        command == "forcing-check" || command == "forcing-preset" ||
        command == "forcing-register" || command == "era5-register") {
#if STREAM_ENGINE_PIXEL
        return stream_engine::runPixel({args.begin() + 1, args.end()});
#else
        std::cerr << "This stream-engine build does not include Pixel modes\n";
        return stream_engine::protocol::kExitUsage;  // 2026-12-15：原硬编码 2，与协议 nonConverged = 2 冲突
#endif
    }
#if STREAM_ENGINE_SCENE
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
#ifdef _WIN32
    // stream-engine's existing GDAL and filesystem interfaces use the local code page. argv[0] (the executable) stays lossy
    // as before; every other argument must survive the conversion or the run stops with an explicit message.
    for (std::size_t index = 0; index < args.size(); ++index) args[index] = localCodePage(args[index], index != 0);
#endif
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    return stream_engine::runScene(static_cast<int>(args.size()), argv.data());
#else
    std::cerr << "Unknown command or unavailable 3D mode: " << command << '\n';
    return stream_engine::protocol::kExitUsage;  // 2026-12-15：用协议常量（原硬编码 64）
#endif
}

} // namespace

#ifdef _WIN32
// 将 Windows 宽字符参数转为 UTF-8；未处理的标准异常写入 stderr 并返回 1。
int wmain(int argc, wchar_t** argv)
#else
// 直接转交窄字符参数；未处理的标准异常写入 stderr 并返回 1。
int main(int argc, char** argv)
#endif
{
    try {
        std::vector<std::string> args;
        args.reserve(argc);
        for (int index = 0; index < argc; ++index) {
#ifdef _WIN32
            args.push_back(std::filesystem::path(argv[index]).u8string());
#else
            args.emplace_back(argv[index]);
#endif
        }
        return dispatch(args);
    } catch (const std::exception& error) {
        std::cerr << "stream-engine: " << error.what() << '\n';
        return 1;
    }
}
