// 原生引擎的子命令边界；未定义的功能开关默认为关闭，调用方按编译配置选择入口。
#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

#ifndef STREAM_ENGINE_PIXEL
#define STREAM_ENGINE_PIXEL 0
#endif
#ifndef STREAM_ENGINE_SCENE
#define STREAM_ENGINE_SCENE 0
#endif
#ifndef STREAM_ENGINE_USD
#define STREAM_ENGINE_USD 0
#endif

namespace stream_engine {

// 接收不含程序名的 UTF-8 参数，运行像元模式或气象数据工具。
int runPixel(const std::vector<std::string>& args);
// 向已打开的能力 JSON 对象追加像元相关字段。
void writePixelCapabilities(std::ostream& output);
// 接收含程序名的原始参数序列，处理场景、设备查询或扩展命令。
int runScene(int argc, char** argv);
// 返回可直接插入 JSON 数组的模式列表片段，不含方括号。
const char* sceneModes();
// 追加三维原生 CPU 路径的功能描述，不负责闭合 JSON 对象。
void writeSceneCapabilities(std::ostream& output);
// 从运行目录定位 OpenUSD 插件；args 从 read 子命令开始，不含 usd。
int runUsd(const std::vector<std::string>& args, const std::filesystem::path& runtimeDirectory);

} // namespace stream_engine
