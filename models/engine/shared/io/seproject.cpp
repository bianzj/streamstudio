// 多求解器工程读取：验证格式与版本，按协议名称选取模式并定位运行资源。

#include "seproject.h"
#include "../physics/engine_protocol_generated.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace stream_engine {

// 按文件名识别 seproject.json，忽略 ASCII 字母大小写，不在此处校验内容。
bool isSeProject(const std::filesystem::path& inputPath)
{
    auto name = inputPath.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(), [](char ch) {
        return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + 'a' - 'A') : ch;
    });
    return name == "seproject.json";
}

namespace {

// 去除可选 UTF-8 BOM，解析 JSON 并校验格式、版本与模式表。
CPLJSONObject readSeProject(const std::filesystem::path& inputPath)
{
    std::ifstream input(inputPath, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open seproject.json: " + inputPath.u8string());
    std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (contents.compare(0, 3, "\xEF\xBB\xBF") == 0) contents.erase(0, 3);
    CPLJSONDocument document;
    if (!document.LoadMemory(contents)) throw std::runtime_error("Invalid seproject.json: " + inputPath.u8string());
    const auto root = document.GetRoot();
    const auto version = root.GetObj("schemaVersion");
    using Type = CPLJSONObject::Type;
    if (root.GetType() != Type::Object || root.GetString("format") != "stream-engine-project" ||
        (version.GetType() != Type::Integer && version.GetType() != Type::Long) || version.ToInteger() != 1)
        throw std::invalid_argument("seproject.json requires format=stream-engine-project and schemaVersion=1");

    if (root.GetObj("modes").GetType() != Type::Object)
        throw std::invalid_argument("seproject.json requires a modes object");
    return root;
}

} // namespace

// 按协议规范化顶层模式名称，缺失或未知时拒绝执行。
std::string readSeProjectExecutionMode(const std::filesystem::path& inputPath)
{
    const auto mode = readSeProject(inputPath).GetObj("mode");
    const auto name = mode.GetType() == CPLJSONObject::Type::String ? mode.ToString() : std::string{};
    const auto canonical = protocol::canonicalSolverMode(name);
    if (canonical.empty())
        throw std::invalid_argument("seproject.json requires a top-level mode: pixelrt, pixeleb, voxelrt, voxeleb, facetrt, faceteb or raytracing");
    return std::string(canonical);
}

// 按规范名称匹配模式段，多个别名冲突时告警并选用首个对象。
CPLJSONObject readSeProjectMode(const std::filesystem::path& inputPath, std::string_view mode)
{
    if (mode.empty())
        throw std::invalid_argument("Run seproject.json directly or specify a solver mode");
    const auto canonical = protocol::canonicalSolverMode(mode);
    const std::string key = canonical.empty() ? std::string(mode) : std::string(canonical);
    const auto modes = readSeProject(inputPath).GetObj("modes");
    // 2026-12-15：遍历 modes 的子键，按协议 canonicalSolverMode 归一化后匹配（protocol 允许的别名 pixel-rt、FacetRT、
    // epixelrt 等都认，大小写不敏感）；原来只精确查 modes.<标准小写> 与 modes.<legacy>。多个键归一化到同一模式时
    // 报告冲突（warning）并取文档中的第一个对象。（本文件已按 /utf-8 编译，见 models/engine/CMakeLists.txt。）
    CPLJSONObject selected;
    std::string selectedName;
    std::vector<std::string> duplicates;
    for (const auto& child : modes.GetChildren()) {
        const std::string name = child.GetName();
        const auto childCanonical = protocol::canonicalSolverMode(name);
        const bool matches = canonical.empty() ? name == key : childCanonical == canonical;
        if (!matches) continue;
        if (selectedName.empty() && child.GetType() == CPLJSONObject::Type::Object) {
            selected = child;
            selectedName = name;
        } else {
            duplicates.push_back(name);
        }
    }
    if (!selectedName.empty() && !duplicates.empty()) {
        std::string list;
        for (const auto& name : duplicates) list += (list.empty() ? "" : ", ") + ("modes." + name);
        std::cerr << "stream-engine: warning: seproject.json has several keys for mode " << key << " (" << list
                  << "); using modes." << selectedName << '\n';
    }
    if (selectedName.empty() || selected.GetType() != CPLJSONObject::Type::Object)
        throw std::invalid_argument("seproject.json requires an object at modes." + key);
    return selected;
}

// 定位引擎运行目录，供寻找随可执行文件部署的资源。
std::filesystem::path runtimeDirectory(const std::string& launcher)
{
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length && length < path.size()) {
        path.resize(length);
        return std::filesystem::path(path).parent_path();
    }
#else
    std::error_code error;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) return path.parent_path();
#endif
    if (launcher.empty()) return std::filesystem::current_path();
    return std::filesystem::absolute(std::filesystem::u8path(launcher)).parent_path();
}

} // namespace stream_engine
