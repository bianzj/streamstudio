#include "seproject.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace stream_engine {

bool isSeProject(const std::filesystem::path& inputPath)
{
    auto name = inputPath.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(), [](char ch) {
        return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + 'a' - 'A') : ch;
    });
    return name == "seproject.json";
}

namespace {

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

std::string readSeProjectExecutionMode(const std::filesystem::path& inputPath)
{
    const auto mode = readSeProject(inputPath).GetObj("mode");
    const auto name = mode.GetType() == CPLJSONObject::Type::String ? mode.ToString() : std::string{};
    constexpr std::string_view supported[] = {"pixelrt", "pixeleb", "voxelrt", "voxeleb", "facetrt", "faceteb", "raytracing"};
    if (std::find(std::begin(supported), std::end(supported), name) == std::end(supported))
        throw std::invalid_argument("seproject.json requires a top-level mode: pixelrt, pixeleb, voxelrt, voxeleb, facetrt, faceteb or raytracing");
    return name;
}

CPLJSONObject readSeProjectMode(const std::filesystem::path& inputPath, std::string_view mode)
{
    if (mode.empty())
        throw std::invalid_argument("Run seproject.json directly or specify a solver mode");
    const auto selected = readSeProject(inputPath).GetObj("modes").GetObj(std::string(mode));
    if (selected.GetType() != CPLJSONObject::Type::Object)
        throw std::invalid_argument("seproject.json requires an object at modes." + std::string(mode));
    return selected;
}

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
