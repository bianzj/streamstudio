#pragma once

#include <cpl_json.h>

#include <filesystem>
#include <string>
#include <string_view>

namespace stream_engine {

bool isSeProject(const std::filesystem::path& inputPath);
std::string readSeProjectExecutionMode(const std::filesystem::path& inputPath);
CPLJSONObject readSeProjectMode(const std::filesystem::path& inputPath, std::string_view mode);
std::filesystem::path runtimeDirectory(const std::string& launcher = {});

} // namespace stream_engine
