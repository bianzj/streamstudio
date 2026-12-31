// 多模式工程的共享入口：识别工程、解析执行模式、读取对应配置和运行目录。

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
